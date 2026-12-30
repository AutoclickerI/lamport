//! Rebind the public Inventory reference without changing any tensor or cost.
//! A result must equal that of a freshly constructed model for each inventory.
use lamport_core::cost::placement::Mode;
use lamport_core::cost::search::{DEFAULT_TIE_BAND, SplitSpace, Stages};
use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::machine::Machine;
use lamport_core::model::ModelSpec;
use sha2::{Digest, Sha256};
use std::io::{self, BufRead};
use std::path::Path;

fn digest(text: &str) -> String {
    Sha256::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for line in io::stdin().lock().lines() {
        let raw = line.unwrap();
        let fields: Vec<_> = raw.split_whitespace().collect();
        let [id, model, device, batch, length, kind] = fields.as_slice() else { panic!("input") };
        let spec = ModelSpec::from_hf_config_path(root.join("models").join(model).join("config.json")).unwrap();
        let inv = Inventory::from_spec(&spec);
        let mut changed = inv.clone();
        for l in &mut changed.layers { l.index += 1001; }
        let mut repeated = inv.clone();
        for l in &mut repeated.layers { l.index = u32::MAX - l.index/2; }
        let m = Machine::load(root.join("machines").join(format!("{device}.yaml"))).unwrap().machine;
        let mut cm = CostModel::new(&inv, &m, Calib::default());
        let st = State { contexts: vec![length.parse().unwrap(); batch.parse().unwrap()], ..State::default() };
        let mode = match *kind { "hal"=>Mode::Hal,"engine"=>Mode::Engine,_=>panic!("mode") };
        let space = SplitSpace { groups: vec![1,2], stages: Stages::Rebalanced, ..SplitSpace::new(m.device_count) };
        let solve = |c:&CostModel<'_>| c.search_with_ties(&Plan::default(),&st,&space,mode,true,DEFAULT_TIE_BAND);
        let mut paired = Vec::new();
        let mut changed_count = 0;
        let mut nonempty = 0;
        for model in [&inv, &changed, &changed, &repeated, &inv] {
            cm.model=model;
            let fresh = CostModel::new(model, &m, Calib::default());
            let a=solve(&cm);
            let b=solve(&fresh);
            let mut p = Plan::default();
            let tier = &m.device.tiers.last().unwrap().name;
            for l in model.layers.iter().step_by(2) {
                p.layer_placement.insert(l.index.to_string(),[("kv".into(),[(tier.clone(),1.0)].into_iter().collect())].into_iter().collect());
            }
            let x=cm.step(&p,&st,*kind=="hal");
            let y=fresh.step(&p,&st,*kind=="hal");
            let h=digest(&format!("{a:?}\n{x:?}"));
            let t=digest(&format!("{b:?}\n{y:?}"));
            changed_count += usize::from(h!=t);
            nonempty += usize::from(b.as_ref().is_ok_and(|r|r.best.as_ref().is_some_and(|v| !v.plan.layer_placement.is_empty())));
            paired.push(format!("{h} {t}"));
        }
        println!("{id}\t{}\t{changed_count}\t{nonempty}\t{}",digest(&paired.join("\n")),paired.join("\t"));
    }
}
