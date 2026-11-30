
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
