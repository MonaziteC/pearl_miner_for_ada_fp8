//! Bounded controller for same-live-job, equal-credited-work host A/B/B/A.
const WARM: usize=6;
const MEASURE: usize=32;
const TOTAL: usize=WARM+MEASURE;
const MAX_ATTEMPTS:u8=3;
const LIMIT_US:u128=35_000_000;
const IS_AHEAD:[bool;4]=[false,true,true,false];
#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub(super) struct Stamp { pub generation:u64,pub ahead:bool,pub refill:bool }
impl Stamp {
    fn forever(ahead:bool)->Self{Self{generation:if ahead{u64::MAX}else{0},ahead,refill:ahead}}
}
#[derive(Clone,Copy,Debug,Default)]
pub(super) struct Sample{
    pub end:u128,pub gpu_begin:u128,pub gpu_end:u128,pub verify:u128,
    pub cpu:u128,pub ahead_hit:bool,pub ahead_rng:u128,pub ahead_meta:u128,
}
#[derive(Clone,Copy,Debug,Default)]
pub(super) struct ArmTimes{
    pub wall:u128,pub idle:u128,pub verify_p95:u128,pub cpu:u128,
    pub ahead_hits:u32,pub ahead_rng:u128,pub ahead_meta:u128,
}
#[derive(Debug)]
pub(super) enum Update {
    None, Started{attempt:u8}, Discard{reason:&'static str}, Next{index:usize},
    Choice{arms:[ArmTimes;4], ahead:bool, verify_ok:bool},
    Control{reason:&'static str},
}
pub(super) struct Abba{
    epoch:Option<u64>, attempts:u8, limit:u128, choice:Option<bool>,
    index:usize, generation:u64, sent:usize, arrivals:usize,
    last_gpu_end:u128, first_settle:u128,
    verify:[u128;MEASURE], slots:[ArmTimes;4],
}
impl Abba{
    pub(super) fn new(now:u128)->Self{
        Self{epoch:None,attempts:0,limit:now+LIMIT_US,choice:None,index:0,generation:0,sent:0,arrivals:0,
            last_gpu_end:0,first_settle:0,verify:[0;MEASURE],slots:[ArmTimes::default();4]}
    }
    pub(super) fn sync(&mut self,now:u128,epoch:Option<u64>,drained:bool)->Update{
        if self.choice.is_some(){return Update::None;}
        if now>=self.limit{
            self.epoch=None;self.choice=Some(false);return Update::Control{reason:"deadline"};
        }
        if self.epoch.is_some()&&epoch!=self.epoch{return self.discard("job_changed");}
        if self.epoch.is_none()&&drained&&epoch.is_some(){
            if self.attempts==MAX_ATTEMPTS{
                self.choice=Some(false);return Update::Control{reason:"retry_bound"};
            }
            self.attempts+=1;self.epoch=epoch;self.index=0;self.slots=[ArmTimes::default();4];self.reset();
            return Update::Started{attempt:self.attempts};
        }
        Update::None
    }
    fn reset(&mut self){
        self.generation+=1;self.sent=0;self.arrivals=0;self.last_gpu_end=0;self.first_settle=0;self.verify.fill(0);
    }
    pub(super) fn discard(&mut self,reason:&'static str)->Update{
        if self.choice.is_some()||self.epoch.is_none(){return Update::None;}
        self.epoch=None;
        Update::Discard{reason}
    }
    pub(super) fn preview(&self,epoch:u64)->Option<Stamp>{
        if let Some(ahead)=self.choice{return Some(Stamp::forever(ahead));}
        if self.epoch!=Some(epoch)||self.sent>=TOTAL{return None;}
        let ahead=IS_AHEAD[self.index];
        Some(Stamp{generation:self.generation,ahead,refill:ahead&&self.sent+1<TOTAL})
    }
    pub(super) fn issued(&mut self){if self.choice.is_none(){self.sent+=1;}}
    pub(super) fn finish(&mut self)->Update{
        if self.choice.is_some(){return Update::None;}
        self.epoch=None;self.choice=Some(false);
        Update::Control{reason:"incomplete_session"}
    }
    pub(super) fn active_generation(&self)->u64{
        if self.choice==Some(true){return u64::MAX;}
        if self.choice.is_none()&&self.epoch.is_some(){return self.generation;}
        0
    }
    pub(super) fn observe(&mut self,epoch:u64,stamp:Stamp,s:Sample)->Update{
        if self.choice.is_some()||self.epoch!=Some(epoch)||stamp.generation!=self.generation{return Update::None;}
        if self.arrivals>=self.sent||s.end==0||s.gpu_end<s.gpu_begin{return self.discard("invalid_clock_or_order");}
        self.arrivals+=1;
        let gap=if self.last_gpu_end!=0{s.gpu_begin.saturating_sub(self.last_gpu_end)}else{0};
        self.last_gpu_end=s.gpu_end;
        if self.arrivals==WARM{self.first_settle=s.end;}
        if self.arrivals>WARM{
            let slot=&mut self.slots[self.index];
            self.verify[self.arrivals-WARM-1]=s.verify;slot.idle+=gap;slot.cpu+=s.cpu;
            slot.ahead_hits+=u32::from(s.ahead_hit);
            slot.ahead_rng+=s.ahead_rng;slot.ahead_meta+=s.ahead_meta;
        }
        if self.arrivals<TOTAL{return Update::None;}
        if s.end<=self.first_settle{return self.discard("invalid_window_time");}
        let slot=&mut self.slots[self.index];
        slot.wall=s.end-self.first_settle;
        self.verify.sort_unstable();
        slot.verify_p95=self.verify[(MEASURE*95).div_ceil(100)-1];
        if self.index<3{self.index+=1;self.reset();return Update::Next{index:self.index};}
        let [a1,b1,b2,a2]=self.slots;
        // Never buy GPU feed with a materially worse independent-verifier tail.
        let verify_ok=b1.verify_p95<=a1.verify_p95+1000&&b2.verify_p95<=a2.verify_p95+1000;
        let ahead=verify_ok&&b1.ahead_hits>0&&b2.ahead_hits>0&&b1.wall<a1.wall&&b2.wall<a2.wall
            &&(a1.wall+a2.wall)*100>=(b1.wall+b2.wall)*105;
        self.choice=Some(ahead);Update::Choice{arms:self.slots,ahead,verify_ok}
    }
}
pub(super) const MEASURED_GROUPS:usize=MEASURE;
pub(super) const WARM_GROUPS:usize=WARM;

#[cfg(test)]
mod tests {
 use super::*;
 fn feed(s:&mut Abba,epoch:u64,clock:&mut u128,us:u128,verify:u128)->Update{
     let mut u=Update::None;
     for _ in 0..TOTAL {
         let stamp=s.preview(epoch).unwrap();s.issued();*clock+=us;
         u=s.observe(epoch,stamp,Sample{end:*clock,gpu_begin:*clock-2,gpu_end:*clock-1,verify,ahead_hit:stamp.ahead,..Sample::default()});
     }
     u
 }
 #[test] fn paired_equal_fresh_arms_automatically_choose_wall_winner(){
     let mut t=Abba::new(0);let mut c=0;assert!(matches!(t.sync(1,Some(8),true),Update::Started{attempt:1}));
     for (i,d) in [38000,35500,35000,39000].into_iter().enumerate(){
         let u=feed(&mut t,8,&mut c,d,26000);
         if i<3{assert!(matches!(u,Update::Next{..}));}
         else{assert!(matches!(u,Update::Choice{ahead:true,..}));}
     }
     assert!(t.preview(9).unwrap().ahead);
 }
 #[test] fn mixed_job_or_uncredited_group_cannot_be_used_in_comparison(){
     let mut t=Abba::new(0);let mut c=0;t.sync(1,Some(8),true);
     feed(&mut t,8,&mut c,38000,26000);
     let old=t.preview(8).unwrap();
     assert!(matches!(t.sync(c,Some(9),false),Update::Discard{..}));
     assert!(t.preview(9).is_none());assert!(matches!(t.sync(c,Some(9),true),Update::Started{attempt:2}));
     assert!(matches!(t.observe(8,old,Sample::default()),Update::None));
     assert!(matches!(t.discard("uncredited"),Update::Discard{..}));
     assert!(t.preview(9).is_none());
 }
 #[test] fn verifier_tail_or_wrong_pair_retains_the_control(){
     for tail in [false,true]{
         let mut t=Abba::new(0);let mut c=0;t.sync(1,Some(8),true);
         feed(&mut t,8,&mut c,38000,26000);
         feed(&mut t,8,&mut c,if tail{33000}else{38500},if tail{28000}else{26000});
         feed(&mut t,8,&mut c,33000,26000);
         assert!(matches!(feed(&mut t,8,&mut c,38000,26000),Update::Choice{ahead:false,..}));
     }
 }
 #[test] fn bounded_restarts_and_time_fall_back_to_control(){
     let mut t=Abba::new(0);
     for i in 0..MAX_ATTEMPTS {
         assert!(matches!(t.sync(1,Some(5+u64::from(i)),true),Update::Started{..}));t.discard("test");
     }
     assert!(matches!(t.sync(2,Some(19),true),Update::Control{reason:"retry_bound"}));
     assert!(!t.preview(21).unwrap().ahead);
     let mut t=Abba::new(5);assert!(matches!(t.sync(5+LIMIT_US,Some(17),true),Update::Control{reason:"deadline"}));
     let mut s=Abba::new(0);s.sync(1,Some(16),true);
     assert!(matches!(s.finish(),Update::Control{reason:"incomplete_session"}));
     assert!(!s.preview(16).unwrap().ahead);
 }
 #[test] fn phase_caps_reservations_including_tail_and_avoids_unused_prefill(){
     let mut t=Abba::new(0);let mut c=0;t.sync(1,Some(8),true);
     feed(&mut t,8,&mut c,38000,27000);
     for idx in 0..TOTAL{let s=t.preview(8).unwrap();assert_eq!(s.refill,idx+1<TOTAL);t.issued();}
     assert!(t.preview(8).is_none());
 }
}
