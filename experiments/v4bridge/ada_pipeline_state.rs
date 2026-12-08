// A production-used lease ledger. All changes and retirement belong to the
// network owner; workers can only return keyed stage results.
use std::collections::VecDeque;
#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub(crate) struct Key { pub seq:u32,pub epoch:u64,pub bits:u32 }
impl Key {
    pub(crate) fn current(self,epoch:u64,bits:u32,frame_complete:bool)->bool{
        frame_complete&&self.epoch==epoch&&self.bits==bits
    }
}
#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub(crate) enum Stage{Prepare,Gpu,Verify,Done}
pub(crate) const MAX_LEASES:usize=2;
pub(crate) struct Book<T>{queue:VecDeque<(Key,Stage,Option<T>)>,last:u32}
impl<T> Book<T>{
    pub(crate) fn new(previous:u32)->Self{Self{queue:VecDeque::new(),last:previous}}
    pub(crate) fn len(&self)->usize{self.queue.len()}
    pub(crate) fn reserve(&mut self,k:Key)->bool{
        if self.len()>=MAX_LEASES||k.seq<=self.last{return false;}
        self.last=k.seq;
        self.queue.push_back((k,Stage::Prepare,None));
        true
    }
    pub(crate) fn transition(&mut self,k:Key,from:Stage,to:Stage)->bool{
        if !matches!((from,to),(Stage::Prepare,Stage::Gpu)|(Stage::Gpu,Stage::Verify)){return false;}
        let Some(s)=self.queue.iter_mut().find(|s|s.0==k&&s.1==from) else{return false;};
        s.1=to;true
    }
    // Only Verify may produce a payload. Skips caused by stale work carry None.
    pub(crate) fn complete(&mut self,k:Key,from:Stage,payload:Option<T>)->bool{
        if from==Stage::Done||(from!=Stage::Verify&&payload.is_some()){return false;}
        let Some(s)=self.queue.iter_mut().find(|s|s.0==k&&s.1==from) else{return false;};
        s.1=Stage::Done;s.2=payload;true
    }
    pub(crate) fn ready(&self)->Option<Key>{
        self.queue.front().and_then(|s|(s.1==Stage::Done).then_some(s.0))
    }
    pub(crate) fn retire(&mut self)->Option<(Key,Option<T>)>{
        self.ready()?;
        self.queue.pop_front().map(|s|(s.0,s.2))
    }
}
#[cfg(test)] mod tests{
    use super::*;
    fn k(seq:u32)->Key{Key{seq,epoch:11,bits:123}}
    fn checked(b:&mut Book<u32>,key:Key,value:u32){
        assert!(b.transition(key,Stage::Prepare,Stage::Gpu));
        assert!(b.transition(key,Stage::Gpu,Stage::Verify));
        assert!(b.complete(key,Stage::Verify,Some(value)));
    }
    #[test] fn two_leases_hold_until_ordered_retirement(){
        let mut b=Book::new(8);assert!(b.reserve(k(9)));assert!(b.reserve(k(10)));assert!(!b.reserve(k(11)));
        checked(&mut b,k(10),2);assert_eq!(b.retire(),None);
        assert!(b.complete(k(9),Stage::Prepare,None));assert_eq!(b.retire(),Some((k(9),None)));
        assert!(b.reserve(k(11)));assert_eq!(b.retire(),Some((k(10),Some(2))));
    }
    #[test] fn wrong_stage_duplicate_and_key_mismatch_never_credit(){
        let mut b=Book::new(0);assert!(b.reserve(k(1)));
        assert!(!b.complete(k(1),Stage::Prepare,Some(3)));
        assert!(!b.transition(Key{epoch:12,..k(1)},Stage::Prepare,Stage::Gpu));
        checked(&mut b,k(1),2);assert!(!b.complete(k(1),Stage::Verify,Some(5)));
        assert_eq!(b.retire(),Some((k(1),Some(2))));assert_eq!(b.retire(),None);
        assert!(!b.reserve(k(1)));assert!(!b.complete(k(1),Stage::Verify,Some(2)));
    }
    #[test] fn stale_epoch_changed_target_or_partial_frame_fails_freshness(){
        assert!(k(1).current(11,123,true));assert!(!k(1).current(12,123,true));
        assert!(!k(1).current(11,124,true));assert!(!k(1).current(11,123,false));
    }
}
