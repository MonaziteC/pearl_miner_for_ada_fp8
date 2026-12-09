// Only this controller can create, dispatch, or retire leases. Each sender
// has one logical worker; no worker reads the pool or commits credit.
use super::*;
use super::pipeline_state::{Book,Key,Stage,MAX_LEASES};
use super::pipeline_abba::{Abba,Stamp,Sample,Update,MEASURED_GROUPS,WARM_GROUPS};
use std::sync::atomic::{AtomicBool,AtomicU64,Ordering};
use std::sync::mpsc::{Receiver,SyncSender,TryRecvError};

const POLL:Duration=Duration::from_millis(1);

#[derive(Default,Clone,Copy)] struct Span{a:u128,b:u128}
impl Span{
    fn begin(a:u128)->Self{Self{a,b:a}}
    fn end(&mut self,origin:Instant){self.b=origin.elapsed().as_micros();}
    fn us(self)->u128{self.b.saturating_sub(self.a)}
    fn intersection(self,other:Self)->u128{self.b.min(other.b).saturating_sub(self.a.max(other.a))}
}
#[derive(Default,Clone,Copy)] struct Timings{
    cpu:Span,quant:Span,scan:Span,verify:Span,sample:[u128;2],
    reserve_us:u128,gpu_dispatch_us:u128,verify_dispatch_us:u128,
    ahead_hit:bool,ahead_rng:u128,ahead_meta:u128,
}
struct Lease{key:Key,job:Job,tmp:Scratch,times:Timings,stamp:Stamp}
struct Prepared{lease:Lease,plan:work::PipelinePlan}
struct Scanned{lease:Lease,committed:work::Work}
struct Checked{lease:Lease,committed:work::Work,hits:Vec<u8>}
enum Event{Prepared(Prepared),Scanned(Scanned),Checked(Checked),Stale(Key,Stage),Fault(anyhow::Error)}
#[derive(Default)] struct Live{epoch:Arc<AtomicU64>,generation:AtomicU64,quit:AtomicBool}
impl Live{
    fn current(&self,k:Key)->bool{!self.quit.load(Ordering::Acquire)&&self.epoch.load(Ordering::Acquire)==k.epoch}
    fn candidate_current(&self,k:Key,stamp:Stamp)->bool{
        stamp.ahead&&self.current(k)&&self.generation.load(Ordering::Acquire)==stamp.generation
    }
    fn stop(&self){self.quit.store(true,Ordering::Release);self.epoch.store(0,Ordering::Release);self.generation.store(0,Ordering::Release);}
}
// The spare input is not a lease: no sequence ID, file, hash or device work exists yet.
fn one_use<T>(slot:&mut Option<(u64,u32,u64,T)>,epoch:u64,bits:u32,generation:u64)->Option<T>{
    slot.take().and_then(|(e,b,g,v)|if (epoch,bits,generation)==(e,b,g){Some(v)}else{None})
}
fn prepare_worker(mut cache:work::Resident,rx:Receiver<Lease>,tx:SyncSender<Event>,live:&Live,origin:Instant){
    let mut queued=None;
    let mut spare:Option<(u64,u32,u64,work::UnboundA)>=None;
    loop{
        let received=if let Some(lease)=queued.take(){Ok(lease)}else if spare.is_none(){rx.recv()}else{
            // A spare must be destroyed even if an invalid/freshness update
            // prevents the controller from issuing another actual lease.
            match rx.recv_timeout(Duration::from_millis(4)){
                Ok(lease)=>Ok(lease),
                Err(mpsc::RecvTimeoutError::Timeout)=>{
                    if let Some((epoch,bits,generation,_))=spare.as_ref(){
                        let k=Key{seq:0,epoch:*epoch,bits:*bits};
                        if !live.candidate_current(k,Stamp{generation:*generation,ahead:true,refill:false}){spare=None;}
                    }
                    if live.quit.load(Ordering::Acquire){break;}
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected)=>break,
            }
        };
        let Ok(mut lease)=received else{break;};
        if live.quit.load(Ordering::Acquire){break;}
        let k=lease.key;
        let stamp=lease.stamp;
        let can_use=live.candidate_current(k,stamp);
        let input=if can_use{one_use(&mut spare,k.epoch,k.bits,stamp.generation)}else{spare.take();None};
        let event=if !live.current(k){Event::Stale(k,Stage::Prepare)} else {
            lease.times.ahead_hit=input.is_some();
            if let Some(a)=&input{lease.times.ahead_rng=a.rng_us;lease.times.ahead_meta=a.meta_us;}
            lease.times.cpu=Span::begin(origin.elapsed().as_micros());
            let q=work::pipeline_prepare(lease.job.header,lease.job.parent,lease.job.bits,&lease.tmp.0,&mut cache,input);
            lease.times.cpu.end(origin);
            match q{
                Ok(plan) if live.current(k)=>Event::Prepared(Prepared{lease,plan}),
                Ok(_)=>Event::Stale(k,Stage::Prepare),
                Err(e)=>Event::Fault(e.context("pipeline CPU prepare")),
            }
        };
        let failed=matches!(&event,Event::Fault(_));
        let refill=matches!(&event,Event::Prepared(_))&&stamp.refill;
        if tx.send(event).is_err()||failed{break;}
        if refill&&live.candidate_current(k,stamp){
            // Only spend spare CPU when this owner has no actual queued lease.
            // Keep the same CPU thread, random generator and exact metadata.
            match rx.try_recv(){
                Ok(next)=>queued=Some(next),
                Err(TryRecvError::Disconnected)=>break,
                Err(TryRecvError::Empty)=>match work::prepare_unbound_a(||live.candidate_current(k,stamp)){
                    Ok(Some(a))=>spare=Some((k.epoch,k.bits,stamp.generation,a)),
                    Ok(None)=>{},
                    Err(e)=>{let _=tx.send(Event::Fault(e.context("pipeline speculative exact A preparation")));break;}
                },
            }
        }
    }
}
fn gpu_one(gpu:&mut Gpu,mut item:Prepared,b_seed:&mut Option<work::DeviceBIdentity>,live:&Live,origin:Instant)->Result<Event>{
    let k=item.lease.key;
    if !live.current(k){return Ok(Event::Stale(k,Stage::Gpu));}
    item.lease.times.quant=Span::begin(origin.elapsed().as_micros());
    // Finish Q and F before declaring B reusable; if we must cancel after F,
    // D releases exactly the A/lease. The separately resident B stays valid.
    let (committed,seed)=item.plan.quantize(b_seed.as_ref(),|m,raw,no,meta|gpu.quant(k.seq,m,raw,no,meta,false),|msg|trace!("{msg}"))?;
    gpu.stage('F',k.seq)?;
    *b_seed=Some(seed);
    item.lease.times.quant.end(origin);
    if !live.current(k){gpu.stage('D',k.seq)?;return Ok(Event::Stale(k,Stage::Gpu));}
    item.lease.times.scan=Span::begin(origin.elapsed().as_micros());
    gpu.scan(k.seq,&item.lease.tmp.0,false)?;
    item.lease.times.scan.end(origin);
    // The producer owns the files until the B receipt. Once B succeeds it
    // already retired the resident GPU sequence; never send D after B.
    Ok(Event::Scanned(Scanned{lease:item.lease,committed}))
}
fn gpu_worker(mut gpu:Gpu,mut b_seed:Option<work::DeviceBIdentity>,rx:Receiver<Prepared>,tx:SyncSender<Event>,live:&Live,origin:Instant){
    while let Ok(item)=rx.recv(){
        if live.quit.load(Ordering::Acquire){break;}
        let e=gpu_one(&mut gpu,item,&mut b_seed,live,origin).unwrap_or_else(|e|Event::Fault(e.context("pipeline GPU owner")));
        let failed=matches!(&e,Event::Fault(_));
        if tx.send(e).is_err()||failed{break;}
    }
}
fn verify_worker(idx:u32,rx:Receiver<Scanned>,tx:SyncSender<Event>,live:&Live,origin:Instant){
    while let Ok(Scanned{mut lease,committed})=rx.recv(){
        if live.quit.load(Ordering::Acquire){break;}
        if !live.current(lease.key){
            if tx.send(Event::Stale(lease.key,Stage::Verify)).is_err(){break;}
            continue;
        }
        lease.times.verify=Span::begin(origin.elapsed().as_micros());
        let r=(||->Result<Checked>{
            lease.times.sample=committed.check_pipeline_pair(&lease.tmp.0)?;
            let hits=hit_file(&lease.tmp.0,idx)?;
            lease.times.verify.end(origin);
            Ok(Checked{lease,committed,hits})
        })();
        // A verification that *ran* and disagreed is fatal even if a newer
        // job has arrived. Never turn a bad sample into a stale success.
        let e=r.map(Event::Checked).unwrap_or_else(|e|Event::Fault(e.context("pipeline official verification")));
        let failed=matches!(&e,Event::Fault(_));
        if tx.send(e).is_err()||failed{break;}
    }
}
fn current(wire:&Wire,lease:&Lease,ready:bool)->bool{
    wire.current.as_ref().is_some_and(|job|lease.key.current(wire.epoch,job.bits,ready)&&job.same(&lease.job))
}
fn on_event(e:Event,book:&mut Book<Checked>,gpu:&SyncSender<Prepared>,verify:&SyncSender<Scanned>,wire:&Wire,ready:bool,stats:&mut Stats,origin:Instant)->Result<()>{
    match e{
        Event::Prepared(mut p)=>{
            let k=p.lease.key;
            if current(wire,&p.lease,ready){
                ensure!(book.transition(k,Stage::Prepare,Stage::Gpu),"invalid prepared lease state");
                p.lease.times.gpu_dispatch_us=origin.elapsed().as_micros();
                gpu.try_send(p).map_err(|_|anyhow::anyhow!("GPU lease mailbox unexpectedly full or closed"))?;
            }else{stale(k,Stage::Prepare,book,stats)?;}
        }
        Event::Scanned(mut p)=>{
            let k=p.lease.key;
            if current(wire,&p.lease,ready){
                ensure!(book.transition(k,Stage::Gpu,Stage::Verify),"invalid scanned lease state");
                p.lease.times.verify_dispatch_us=origin.elapsed().as_micros();
                verify.try_send(p).map_err(|_|anyhow::anyhow!("verifier lease mailbox unexpectedly full or closed"))?;
            }else{stale(k,Stage::Gpu,book,stats)?;}
        }
        Event::Checked(p)=>{
            let k=p.lease.key;
            ensure!(book.complete(k,Stage::Verify,Some(p)),"invalid verified lease state");
        }
        Event::Stale(k,stage)=>stale(k,stage,book,stats)?,
        Event::Fault(e)=>return Err(e),
    }
    Ok(())
}
fn stale(k:Key,stage:Stage,book:&mut Book<Checked>,stats:&mut Stats)->Result<()>{
    ensure!(book.complete(k,stage,None),"invalid discarded lease state");
    stats.stale_jobs+=1;
    trace!("[ADA_STALE] epoch={} seq={} stage={stage:?} credited=0",k.epoch,k.seq);
    Ok(())
}
fn has_time(s:&Settings,start:Instant)->bool{
    !ui::stopping()&&(s.seconds==0||start.elapsed()<Duration::from_secs(s.seconds))
}
fn trial_update(update:Update,wire:&Wire){
    match update{
        Update::None=>{},
        Update::Started{attempt}=>{
            if let Some(job)=&wire.current{trace!("[ADA_HOST_ABBA_START] attempt={attempt} epoch={} match_id={} share_nbits={:08x} warm_groups={WARM_GROUPS} measured_groups={MEASURED_GROUPS} order=A/B/B/A online=1",
                wire.epoch,job.match_id(),job.bits);}
        }
        Update::Discard{reason}=>trace!("[ADA_HOST_ABBA_DISCARD] reason={reason} comparable=0"),
        Update::Next{index}=>trace!("[ADA_HOST_ABBA_ARM] stage={} next={} previous_completed=1",index+1,if index==3{"control"}else{"ahead"}),
        Update::Control{reason}=>trace!("[ADA_HOST_ABBA] reason={reason} comparable=0 selected=control"),
        Update::Choice{arms,ahead,verify_ok}=>{
            let [a1,b1,b2,a2]=arms;
            for (arm,m) in ["A1","B1","B2","A2"].into_iter().zip(arms){
                trace!("[ADA_HOST_ABBA_ARM_RESULT] arm={arm} measured_groups={MEASURED_GROUPS} wall_us={} gpu_idle_sum_us={} verify_p95_us={} cpu_prep_sum_us={} prefetch_hits={} prefetched_rng_sum_us={} prefetched_meta_sum_us={}",
                    m.wall,m.idle,m.verify_p95,m.cpu,m.ahead_hits,m.ahead_rng,m.ahead_meta);
            }
            let a=a1.wall+a2.wall;let b=b1.wall+b2.wall;
            trace!("[ADA_HOST_ABBA] comparable=1 measured_groups_per_arm={MEASURED_GROUPS} old_us={a} new_us={b} pair1_saved_us={} pair2_saved_us={} gain_percent={:.3} verify_tail_ok={} original_official_samples=2 selected={}",
                a1.wall as i128-b1.wall as i128,a2.wall as i128-b2.wall as i128,(a as f64/b as f64-1.0)*100.0,u8::from(verify_ok),if ahead{"ahead"}else{"control"});
        }
    }
}
pub(super) fn run(s:&Settings,wire:&mut Wire,stats:&mut Stats,start:Instant,gpu:Gpu,mut cache:work::Resident,
    mut seq:u32,mut next_send:Option<Instant>)->Result<()>{
    let (revision,backend)=gpu.active()?;
    let backend=backend.to_owned();
    let mut book=Book::new(seq);
    let b_seed=cache.take_pipeline_b();
    let live=Live::default();
    let child=gpu.child.clone();
    wire.pipeline_epoch=Some(live.epoch.clone());
    let result=thread::scope(|scope|->Result<()>{
        let (pt,pr)=mpsc::sync_channel(MAX_LEASES);
        let (gt,gr)=mpsc::sync_channel(MAX_LEASES);
        let (vt,vr)=mpsc::sync_channel(MAX_LEASES);
        let (et,er)=mpsc::sync_channel(MAX_LEASES*3);
        let gate=&live;
        let tx=et.clone();
        scope.spawn(move||prepare_worker(cache,pr,tx,gate,start));
        let tx=et.clone();
        scope.spawn(move||gpu_worker(gpu,b_seed,gr,tx,gate,start));
        let idx=s.gpu;
        scope.spawn(move||verify_worker(idx,vr,et,gate,start));
        trace!("[ADA_PIPELINE] enabled=1 max_leases={MAX_LEASES} gpu_owners=1 net_owners=1 official_samples=2 algorithm={revision} backend={backend}");
        let work=(||->Result<()>{
            let mut last_job=Instant::now();
            let mut last_log=Instant::now();
            let mut previous:Option<Timings>=None;
            let mut pending=None;
            let mut trial=Abba::new(start.elapsed().as_micros());
            while has_time(s,start){
                let ready=wire.ready()?;
                // A partially read frame is not a new identity. Endpoints
                // can only advance the trusted epoch through Wire::advance.
                let job_epoch=wire.current.as_ref().map(|_|wire.epoch);
                trial_update(trial.sync(start.elapsed().as_micros(),job_epoch,ready&&book.len()==0),wire);
                live.generation.store(trial.active_generation(),Ordering::Release);
                if wire.current.is_some(){last_job=Instant::now();}
                else{ensure!(last_job.elapsed()<Duration::from_secs(90),"no valid V4 work available");}
                ui::phase(if ready&&wire.current.is_some(){ui::Phase::Mining}else{ui::Phase::Waiting});
                if let Some(e)=pending.take(){on_event(e,&mut book,&gt,&vt,wire,ready,stats,start)?;}
                for _ in 0..MAX_LEASES*3{
                    match er.try_recv(){
                        Ok(e)=>on_event(e,&mut book,&gt,&vt,wire,ready,stats,start)?,
                        Err(TryRecvError::Empty)=>break,
                        Err(TryRecvError::Disconnected)=>bail!("pipeline workers disconnected"),
                    }
                }
                while let Some(k)=book.ready(){
                    if !has_time(s,start){break;}
                    // A partial/flooded frame is not evidence that a verified
                    // current job is stale; hold it until a fresh drain.
                    let ready=wire.ready()?;
                    if !ready&&k.epoch==wire.epoch{break;}
                    let (_,data)=book.retire().context("missing ordered retirement")?;
                    let retired_us=start.elapsed().as_micros();
                    if let Some(data)=data{
                        let t=data.lease.times;
                        let (prep_overlap,verify_overlap)=previous.map_or((0,0),|p|(
                            t.scan.intersection(p.cpu).max(p.scan.intersection(t.cpu)),
                            t.scan.intersection(p.verify).max(p.scan.intersection(t.verify))));
                        previous=Some(t);
                        trace!("[ADA_PIPELINE_GROUP] epoch={} seq={} scan_cpu_prep_overlap_us={prep_overlap} scan_cpu_verify_overlap_us={verify_overlap} quant_owner_us={} verify0_us={} verify1_us={} timebase=host",
                            k.epoch,k.seq,t.quant.us(),t.sample[0],t.sample[1]);
                        // Only the network owner sees this, after ordered
                        // ledger retirement and both original official checks.
                        let prior_credit=stats.work;
                        let prior_submit=stats.sent;
                        settle(s,wire,stats,start,k.epoch,k.seq,&data.lease.job,&data.committed,data.hits,
                            GroupWall{prepare_us:t.cpu.us()+t.quant.us(),gpu_batch_us:t.scan.us(),verify_samples_us:t.verify.us()},&mut next_send)?;
                        let settled_us=start.elapsed().as_micros();
                        let update=if stats.work==prior_credit+1&&wire.epoch==k.epoch {
                            // Real shares still submit, but unequal ACK latency
                            // is not evidence of one host arm being faster.
                            if stats.sent!=prior_submit{trial.discard("share_ack_in_window")}
                            else{trial.observe(k.epoch,data.lease.stamp,Sample{end:settled_us,gpu_begin:t.quant.a,gpu_end:t.scan.b,
                                verify:t.verify.us(),cpu:t.cpu.us(),ahead_hit:t.ahead_hit,ahead_rng:t.ahead_rng,ahead_meta:t.ahead_meta})}
                        }else{trial.discard("stale_or_uncredited")};
                        trial_update(update,wire);
                        live.generation.store(trial.active_generation(),Ordering::Release);
                        trace!("[ADA_PIPELINE_TIMELINE] epoch={} seq={} reserved_us={} cpu_begin_us={} cpu_end_us={} gpu_handoff_us={} gpu_begin_us={} quant_done_us={} scan_begin_us={} gpu_done_us={} verify_handoff_us={} verify_begin_us={} verify_done_us={} retire_us={retired_us} settle_done_us={settled_us} credited={} timebase=host_session ahead={} ahead_hit={} ahead_rng_us={} ahead_meta_us={}",
                            k.epoch,k.seq,t.reserve_us,t.cpu.a,t.cpu.b,t.gpu_dispatch_us,t.quant.a,t.quant.b,t.scan.a,t.scan.b,t.verify_dispatch_us,t.verify.a,t.verify.b,u8::from(stats.work!=prior_credit),u8::from(data.lease.stamp.ahead),u8::from(t.ahead_hit),t.ahead_rng,t.ahead_meta);
                    }else{
                        trial_update(trial.discard("stale_lease"),wire);
                        live.generation.store(trial.active_generation(),Ordering::Release);
                    }
                }
                if !has_time(s,start){break;}
                if book.len()<MAX_LEASES&&wire.ready()?{
                    // Re-drain after settlement: a target/header update cannot
                    // open a trial or reserve another arm with an older tuple.
                    let job_epoch=wire.current.as_ref().map(|_|wire.epoch);
                    trial_update(trial.sync(start.elapsed().as_micros(),job_epoch,book.len()==0),wire);
                    live.generation.store(trial.active_generation(),Ordering::Release);
                    if let (Some(job),Some(stamp))=(wire.current.clone(),trial.preview(wire.epoch)){
                        seq=seq.checked_add(1).context("worker sequence overflow")?;
                        let key=Key{seq,epoch:wire.epoch,bits:job.bits};
                        let tmp=Scratch::create()?;
                        ensure!(book.reserve(key),"lease cap or monotonicity violated");
                        let times=Timings{reserve_us:start.elapsed().as_micros(),..Timings::default()};
                        trial.issued();
                        pt.try_send(Lease{key,job,tmp,times,stamp})
                            .map_err(|_|anyhow::anyhow!("CPU lease mailbox unexpectedly full or closed"))?;
                    }
                }
                if last_log.elapsed()>=Duration::from_secs(5){stats.log(start.elapsed().as_secs_f64(),wire.last_valid_epoch);last_log=Instant::now();}
                match er.recv_timeout(POLL){
                    Ok(e)=>pending=Some(e),
                    Err(mpsc::RecvTimeoutError::Timeout)=>{},
                    Err(mpsc::RecvTimeoutError::Disconnected)=>bail!("pipeline workers disconnected"),
                }
            }
            trial_update(trial.finish(),wire);
            stats.log(start.elapsed().as_secs_f64(),wire.last_valid_epoch);
            Ok(())
        })();
        // Stop sending before joining. The original GPU 30s watchdog still
        // covers every blocking operation; a session stop also kills only
        // this child to release an in-flight pipe, never the user's processes.
        live.stop();
        drop(pt);drop(gt);drop(vt);
        if let Ok(mut c)=child.lock(){let _=c.kill();}
        work
    });
    wire.pipeline_epoch=None;
    result
}

#[cfg(test)]
mod ahead_tests{
    use super::one_use;
    #[test]fn ahead_slot_moves_once_and_rejects_wrong_epoch_target_or_comparison_arm(){
        let mut slot=Some((2,11,5,String::from("unbound")));
        assert_eq!(one_use(&mut slot,2,11,5).as_deref(),Some("unbound"));
        assert!(one_use(&mut slot,2,11,5).is_none());
        for (e,b,g) in [(3,11,5),(2,12,5),(2,11,6)]{
            let mut slot=Some((2,11,5,String::from("unbound")));
            assert!(one_use(&mut slot,e,b,g).is_none());assert!(slot.is_none());
        }
    }
}
