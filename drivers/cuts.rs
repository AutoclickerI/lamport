//! Exact partition regressions. Print every result and every inclusive boundary.
use lamport_core::cost::{Calib,CostModel,Inventory,Plan,State};
use lamport_core::cost::placement::Mode;
use lamport_core::machine::Machine;
use lamport_core::model::ModelSpec;
use sha2::{Digest,Sha256};
use std::path::Path;
fn emit(tag:&str,cm:&CostModel<'_>,p:&Plan,s:&State,mode:Mode,limit:Option<f64>)->Option<f64>{
 let r=cm.exact_stages(p,s,mode,limit);
 let raw=format!("{r:?}");
 let key=Sha256::digest(raw.as_bytes()).iter().map(|v|format!("{v:02x}")).collect::<String>();
 let val=match &r{
    Ok(Some(x))=>Some(x.step.tpot),
    _=>None,
 };
 let status=match r{Ok(Some(_))=>"plan", Ok(None)=>"none", Err(_)=>"error"};
 println!("{}\t{:?}\t{}\t{}\t{:?}",tag,limit.map(f64::to_bits),status,key,val.map(f64::to_bits));
 val
}
fn main() {
 let root=Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
 let mut plans=0;
 for (name,platform) in [("gemma-3-1b","h100x8-nvlink"),("llama-3.2-1b","a100x8-nvlink"),("olmo-2-0425-1b-instruct","mi325x8-xgmi"),("llama-3.2-3b","b200x8-nvlink")]{
   let model=ModelSpec::from_hf_config_path(&root.join("models").join(name).join("config.json")).unwrap();
   let inv=Inventory::from_spec(&model);
   let mut alt=inv.clone();
   for v in &mut alt.layers{v.index+=1024;}
   let hw=Machine::load(root.join(format!("machines/{platform}.yaml"))).unwrap().machine;
   let other=hw.clone();
   let mut cm=CostModel::new(&inv,&hw,Calib::default());
   for (depth,g) in [(2,1),(2,3),(3,1)]{
     let p=Plan{pp:depth,groups_in_flight:g,..Plan::default()};
     let s=State{contexts:vec![31.0;12],..State::default()};
     let tag=format!("{name}-{depth}-{g}");
     let mut index=0usize;
     let mut update=|cm:&CostModel<'_>,s:&State,m,l| {
        let word=format!("{tag}-{index}");index+=1;
        emit(&word,cm,&p,s,m,l)
     };
     let _=update(&cm,&s,Mode::Hal,Some(f64::NEG_INFINITY));
     let reference=update(&cm,&s,Mode::Hal,None);
     let t=reference.unwrap_or(0.0);
     plans+=usize::from(reference.is_some());
     for l in [Some(t),Some(t.next_up()),Some(t.next_down()),Some(f64::NAN),Some(0.0),Some(f64::INFINITY),None] {
        update(&cm,&s,Mode::Hal,l);
     }
     update(&cm,&s,Mode::Engine,None);
     let mut different=s.clone();different.contexts[3]=777.0;
     update(&cm,&different,Mode::Hal,None);
     cm.calib.c0_s*=2.0;update(&cm,&s,Mode::Hal,None);cm.calib.c0_s*=0.5;
     cm.model=&alt;update(&cm,&s,Mode::Hal,None);cm.model=&inv;
     cm.mv.m=&other;update(&cm,&s,Mode::Hal,None);cm.mv.m=&hw;
     update(&cm,&s,Mode::Hal,None);
   }
 }
 assert_eq!(plans,12);
}
