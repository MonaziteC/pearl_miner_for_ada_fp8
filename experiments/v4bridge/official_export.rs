
// Local benchmark export, appended to official verify.rs.
// All policy, quantization, transcript and verifier implementations untouched.
pub fn ada_bridge_record(header: &IncompleteBlockHeader, proof: &PlainProofV4) -> Result<Vec<u8>> {
    use crate::v4::api::{
        layout::lane_assignment,
        public_params::Device,
        utils::{B200, xor_fold_extract},
        proof_utils::nbits_to_difficulty,
    };
    use primitive_types::U256;
    let (pp, a, b) = prepare_policy_inputs(header, proof)?;
    let k = pp.common_dim() as usize;
    let h = pp.h() as usize;
    let w = pp.w() as usize;
    ensure!(pp.common().device == Device::B200 && h == 16 && w == 16 && k == 1024,
        "bridge accepts only official dense B200 16x16x1024 candidates");
    // Match the actual jackpot policy's final partial value, not an independent
    // approximation. Also compare the official policy's folded message.
    let parts = B200 {}.matmul_fp8_partials(&a.built.noised_part, &b.built.noised_part, h, w, k)?;
    let acc: Vec<f32> = parts.iter().map(|v| *v.last().unwrap()).collect();
    let msg = xor_fold_extract(&acc, &lane_assignment(h,w));
    let policy = JackpotPolicy::for_device(Device::B200).evaluate(&a,&b,k,h,w)?;
    if let Some(ref m) = policy { ensure!(*m == msg, "official policy fold mismatch"); }
    let seed = pp.noise_seeds(header).a;
    let key = pp.jackpot_key(header);
    let ticket = compute_jackpot_ticket(&seed,&msg);
    let target = nbits_to_difficulty(header.nbits);
    let adjustment = (h*w*k) as u32;
    let bound = if target > U256::MAX / adjustment { U256::MAX } else { target * adjustment };
    let mut bound_bytes=[0u8;32];
    bound.to_little_endian(&mut bound_bytes);
    let wins = check_jackpot_difficulty(&ticket.jackpot,header.nbits,h as u32,w as u32,k as u32).is_ok();
    let accepted = verify_plain_proof(header,proof,None).is_ok();
    ensure!(accepted == (policy.is_some() && wins), "official verifier disagrees with policy/difficulty");
    let mut out=Vec::with_capacity(33954);
    out.extend_from_slice(&a.built.noised_part);
    out.extend_from_slice(&b.built.noised_part);
    for x in acc { out.extend_from_slice(&x.to_bits().to_le_bytes()); }
    out.extend_from_slice(&key);
    out.extend_from_slice(&msg);
    out.extend_from_slice(&ticket.jackpot);
    out.extend_from_slice(&bound_bytes);
    out.push(policy.is_some() as u8);
    out.push(accepted as u8);
    ensure!(out.len()==33954,"record size changed");
    Ok(out)
}

// Production-shaped dense job bridge. The opened strip is authenticated
// against a single shared commitment, not a concatenation of independent jobs.
pub fn ada_scan_inputs(header:&IncompleteBlockHeader,proof:&PlainProofV4)->Result<(Vec<u8>,Vec<u8>,[u8;32],[u8;32])>{
    use crate::v4::api::{public_params::Device,proof_utils::nbits_to_difficulty};
    use primitive_types::U256;
    let (pp,a,b)=prepare_policy_inputs(header,proof)?;
    ensure!(pp.common().device==Device::B200 && pp.h()==16 && pp.w()==32,"unexpected scan layout");
    let k=pp.common_dim();
    let target=nbits_to_difficulty(header.nbits);
    let adj=pp.h()*pp.w()*k;
    let bound=if target>U256::MAX/adj {U256::MAX}else{target*adj};
    let mut bytes=[0u8;32];bound.to_little_endian(&mut bytes);
    Ok((a.built.noised_part,b.built.noised_part,pp.jackpot_key(header),bytes))
}
pub fn ada_scan_digest(header:&IncompleteBlockHeader,proof:&PlainProofV4)->Result<[u8;32]>{
    use crate::v4::api::{utils::{B200,xor_fold_extract},layout::lane_assignment};
    let (pp,a,b)=prepare_policy_inputs(header,proof)?;
    let k=pp.common_dim() as usize;let h=pp.h() as usize;let w=pp.w() as usize;
    let v=B200{}.matmul_fp8(&a.built.noised_part,&b.built.noised_part,None,h,w,k)?;
    let msg=xor_fold_extract(&v,&lane_assignment(h,w));
    Ok(compute_jackpot_ticket(&pp.noise_seeds(header).a,&msg).jackpot)
}

// Public benchmark adapter calls existing crate-private transcript functions unchanged.
pub fn ada_scan_keys(header:&IncompleteBlockHeader,parent:&crate::v4::api::primitives::BlockHeader)->([u8;32],[u8;32]){
    (crate::v4::api::transcript::key_a(header),crate::v4::api::transcript::key_b(parent))
}

pub fn ada_scan_share_bound(bits:u32,h:u32,w:u32,k:u32)->[u8;32]{
    use primitive_types::U256;
    use crate::v4::api::proof_utils::nbits_to_difficulty;
    let t=nbits_to_difficulty(bits);let adj=h*w*k;
    let b=if t>U256::MAX/adj{U256::MAX}else{t*adj};
    let mut v=[0u8;32];b.to_little_endian(&mut v);v
}

pub fn ada_scan_full_inputs(header:&IncompleteBlockHeader,proof:&PlainProofV4,a:&[u8],b:&[u8])->Result<(Vec<u8>,Vec<u8>)>{
    use crate::v4::api::noise::sample_noise;
    let (_,pp)=proof.parse_proof(header)?;
    let k=pp.common_dim() as usize;
    let rank=pp.rank() as u16;
    ensure!(a.len()%k==0&&b.len()%k==0&&!a.is_empty()&&!b.is_empty(),"bad full operand dimensions");
    let ra:Vec<u32>=(0..(a.len()/k) as u32).collect();
    let rb:Vec<u32>=(0..(b.len()/k) as u32).collect();
    let noise=sample_noise(k,rank,pp.noise_seeds(header),&ra,&rb);
    let quant=Fp8E4M3Quant::new(pp.common().device);
    let build=|v:&[u8],n:&OperandNoise|->Result<Vec<u8>>{
        let ints:Vec<i8>=v.iter().map(|&x|x as i8).collect();
        let rows=ints.len()/k;
        let scales=vec![0x3f80u16;ints.len()/BLOCK_SIZE];
        let norms=exact_norms(&ints,&scales,rows,k,BLOCK_SIZE)?;
        Ok(quant.noisy_quantize(&ints,&scales,n,&norms)?.noised_part)
    };
    Ok((build(a,&noise.a)?,build(b,&noise.b)?))
}

// Cache is scoped to a single worker's fixed B matrix and authenticated seed.
// The key is derived from the exact same parsed proof used by the verifier.
#[derive(Default)]
pub struct AdaPrepCache25{seed_b:Option<[u8;32]>,qb:Vec<u8>}
pub fn ada_scan_cached25<F>(header:&IncompleteBlockHeader,proof:&PlainProofV4,a:&[u8],b:&[u8],cache:&mut AdaPrepCache25,mut noise_fn:F)->Result<(Vec<u8>,Vec<u8>,[u8;32],bool)>
where F:FnMut(&[u8],&[u8],usize,usize)->Result<Vec<f32>>{
    use crate::v4::api::noise::sample_noise;
    let (_,pp)=proof.parse_proof(header)?;
    let k=pp.common_dim() as usize;let rank=pp.rank() as u16;
    ensure!(rank==32&&a.len()%k==0&&b.len()%k==0,"prep25 geometry");
    let seeds=pp.noise_seeds(header);
    let reuse=cache.seed_b==Some(seeds.b)&&cache.qb.len()==b.len();
    let ra:Vec<u32>=(0..(a.len()/k) as u32).collect();
    let rb:Vec<u32>=if reuse{vec![]}else{(0..(b.len()/k) as u32).collect()};
    let noise=sample_noise(k,rank,seeds,&ra,&rb);
    let quant=Fp8E4M3Quant::new(pp.common().device);
    let mut build=|v:&[u8],n:&OperandNoise|->Result<Vec<u8>>{
        let ints:Vec<i8>=v.iter().map(|&x|x as i8).collect();
        let rows=ints.len()/k;let scales=vec![0x3f80u16;ints.len()/BLOCK_SIZE];
        let t=std::time::Instant::now();
        let norms={
            use plonky2_maybe_rayon::*;
            let chunks:Result<Vec<Vec<(u16,u16)>>>=(0..rows.div_ceil(32)).into_par_iter().map(|i|{
                let lo=i*32;let hi=(lo+32).min(rows);
                exact_norms(&ints[lo*k..hi*k],&scales[lo*k/BLOCK_SIZE..hi*k/BLOCK_SIZE],hi-lo,k,BLOCK_SIZE)
            }).collect();
            chunks?.concat()
        };
        let norm_s=t.elapsed().as_secs_f64();
        let t=std::time::Instant::now();
        let external=noise_fn(&n.e,&n.f,rows,k)?;
        let noise_s=t.elapsed().as_secs_f64();
        let t=std::time::Instant::now();
        // Independent row chunks, each retaining the original quantizer's exact
        // order and BF16 rounding. No change to per-row scales or verifier.
        use plonky2_maybe_rayon::*;
        let chunk=32usize;
        let parts:Result<Vec<Vec<u8>>>=(0..rows.div_ceil(chunk)).into_par_iter().map(|i|{
            let lo=i*chunk;let hi=(lo+chunk).min(rows);
            let small=OperandNoise{e:n.e[lo*32..hi*32].to_vec(),f:n.f.clone()};
            Ok(quant.noisy_quantize_external25(&ints[lo*k..hi*k],&scales[lo*k/BLOCK_SIZE..hi*k/BLOCK_SIZE],&small,&norms[lo..hi],&external[lo*k..hi*k])?.noised_part)
        }).collect();
        let out=parts?.concat();
        println!("[PREP25_STAGE] rows={rows} norms_s={norm_s:.6} noise_s={noise_s:.6} quant_s={:.6}",t.elapsed().as_secs_f64());
        Ok(out)
    };
    let qa=build(a,&noise.a)?;
    if !reuse{cache.qb=build(b,&noise.b)?;cache.seed_b=Some(seeds.b);}
    Ok((qa,cache.qb.clone(),pp.jackpot_key(header),reuse))
}
pub fn ada_scan_noise_cpu25(e:&[u8],f:&[u8],m:usize,n:usize)->Result<Vec<f32>>{
    use crate::v4::api::public_params::Device;
    Device::B200.matmul_fp8_parallel(e,f,m,n,32)
}
