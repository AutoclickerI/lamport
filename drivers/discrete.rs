//! Exercise the public step API repeatedly on a single model. All inputs are
//! generated independently of results. Hash the full Debug result, including errors.
use lamport_core::cost::{Calib,CostModel,Inventory,Plan,State};
use lamport_core::machine::{Machine,NumFormat};
use lamport_core::model::ModelSpec;
use std::io::{self,BufRead};
use std::path::Path;
use sha2::{Digest,Sha256};

fn main() {
 let base=Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
 for line in io::stdin().lock().lines() {
  let text=line.unwrap();
  let args:Vec<_>=text.split_whitespace().collect();
  let [id,model,machine,batch,len,seed]=args.as_slice() else {panic!("bad record")};
  let b:usize=batch.parse().unwrap();
  let c:f64=len.parse().unwrap();
  let j:usize=seed.parse().unwrap();
  let inv=Inventory::from_spec(&ModelSpec::from_hf_config_path(base.join("models").join(model).join("config.json")).unwrap());
  let m=Machine::load(base.join("machines").join(format!("{machine}.yaml"))).unwrap().machine;
  let cm=CostModel::new(&inv,&m,Calib::default());
  let tier=&m.device.tiers[0].name;
  let second=&m.device.tiers.last().unwrap().name;
  let d=[8,4,2,1].into_iter().find(|p|m.device_count%p==0).unwrap();
  let moe=inv.layers.iter().find_map(|l|l.moe.as_ref());
  let mut plan=Plan {dp:d,expert_parallel:moe.is_some(),default_placement:Some([(tier.clone(),1.)].into_iter().collect()),..Plan::default()};
  let mut state=State {contexts:vec![c;b],..State::default()};
  let emit=|phase:&str,p:&Plan,s:&State,hal:bool|{
   let y=cm.step(p,s,hal);
   let status=match &y {Ok(x)=>if x.feasible{"ok"}else{"infeasible"},Err(_)=>"error"};
   let digest=Sha256::digest(format!("{y:?}").as_bytes());
   let hex:String=digest.iter().map(|b|format!("{b:02x}")).collect();
   println!("{id}\t{phase}\t{}\t{d}\t{status}\t{hex}",moe.map_or(0,|l|l.experts));
  };
  emit("base",&plan,&state,true);
  if let Some(e)=moe {
    let k=e.top_k as f64;let n=e.experts as usize;
    let mut raw:Vec<_>=(0..n).map(|i|1.+((i*19+j)%67)as f64/83.).collect();
    let sum=raw.iter().sum::<f64>();
    for v in &mut raw{*v=(*v*k)/sum;}
    if raw.iter().any(|&v|v>1.) {raw.fill(k/n as f64);}
    state.expert_popularity=Some(raw);
  }
  let original=state.clone();
  emit("skew",&plan,&state,false);
  emit("skew-again",&plan,&state,false);
  if let Some(v)=&mut state.expert_popularity {v.reverse();}
  emit("reverse",&plan,&state,false);
  if let Some(v)=&mut state.expert_popularity {let n=v.len().max(1);v.rotate_left(j%n);}
  state.contexts[0]=c+17.;
  emit("rotate",&plan,&state,true);
  let mut placed=plan.clone();
  for l in inv.layers.iter().step_by(2) {
   placed.layer_placement.insert(l.index.to_string(),[("kv".into(),[(second.clone(),1.)].into_iter().collect())].into_iter().collect());
  }
  emit("sparse",&placed,&state,true);
  if let Some(e)=moe {
   placed.expert_tiers=Some((0..e.experts).map(|q|if q%2==0 {tier.clone()}else{second.clone()}).collect());
   emit("route",&placed,&state,true);
   let mut replicate=plan.clone();replicate.redundant_experts=1;
   emit("one-replica",&replicate,&state,true);
   replicate.redundant_experts=d-e.experts%d;
   emit("redundant",&replicate,&state,true);
   let mut malformed=state.clone();
   malformed.expert_popularity=Some(Vec::new());
   emit("empty-population",&plan,&malformed,true);
   malformed.expert_popularity=Some(vec![0.;e.experts as usize]);
   emit("wrong-sum",&plan,&malformed,true);
  }
  placed.default_placement=Some([("absent-tier".into(),1.)].into_iter().collect());
  emit("bad-tier",&placed,&state,true);
  plan.weight_format=NumFormat::Fp8;
  emit("fp8",&plan,&state,false);
  plan.weight_format=Plan::default().weight_format;
  emit("revisit",&plan,&original,false);
 }
}
