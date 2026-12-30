use lamport_core::cost::placement::Mode;
use lamport_core::cost::search::{SplitSpace, Stages, DEFAULT_TIE_BAND};
use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::machine::{Machine, NumFormat};
use lamport_core::model::ModelSpec;
use std::io::{self,BufRead,Write};
use std::path::Path;
use sha2::{Digest,Sha256};
fn main() {
    let root=Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for line in io::stdin().lock().lines().map_while(Result::ok){
        let line:Vec<_>=line.split_whitespace().collect();
        let [id,md,mach,kind,b,c]=line.as_slice() else { panic!() };
        let model=ModelSpec::from_hf_config_path(root.join("models").join(md).join("config.json")).unwrap();
        let inv=Inventory::from_spec(&model);
        let m=Machine::load(root.join(format!("machines/{mach}.yaml"))).unwrap().machine;
        let cm=CostModel::new(&inv,&m,Calib::default());
        let mode=if *kind=="hal"{Mode::Hal}else{Mode::Engine};
        let weights=if mach.starts_with("corsair-"){NumFormat::Mxint8}else{NumFormat::Bf16};
        let base=Plan {weight_format:weights,kv_format:NumFormat::Bf16,..Plan::default()};
        let state=State{contexts:vec![c.parse::<f64>().unwrap();b.parse::<usize>().unwrap()],..State::default()};
        let space=SplitSpace{groups:vec![1,2],stages:Stages::Rebalanced,..SplitSpace::new(m.device_count)};
        let res=cm.search_with_ties(&base,&state,&space,mode,true,DEFAULT_TIE_BAND).unwrap();
        let mut row=Vec::new();
        let mut times=Vec::new();
        for pl in res.best.iter().chain(&res.ties){
            row.push(format!("{:?} {:016x}",pl.plan,pl.step.tpot.to_bits()));
            times.push((pl.plan.tp,pl.plan.dp,pl.plan.pp,pl.plan.expert_parallel,pl.plan.groups_in_flight,pl.step.tpot*1000.));
        }
        let hash=hex::encode(Sha256::digest(row.join("\n").as_bytes()));
        println!("{}\t{}\t{}\t{}\t{}\t{}",id,hash,res.candidates,res.placed,res.pruned,serde_json::to_string(&times).unwrap());
        io::stdout().flush().unwrap();
    }
}
