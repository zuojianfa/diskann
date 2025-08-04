use std::any::Any;
use std::collections::BTreeSet;
use std::hash::Hash;
use std::io::BufReader;
use std::ops::Mul;
use std::os::windows::fs::MetadataExt;
use std::path::Path;
use std::str::FromStr;
use std::{fs::File, io::Read};

use byteorder::{NativeEndian, ReadBytesExt};
use vector::FullPrecisionDistanceAny;

use crate::common::{ANNError, ANNResult, AlignedBoxWithSlice};
use crate::disk_search::PQFlashIndex;
use crate::index::percentile_stats::{get_mean_stats, get_percentile_stats, QueryStats};
use crate::utils::round_up;

pub fn file_exists(path: &str) -> bool {
    Path::new(path).exists()
}

pub fn load_aligned_bin_impl<T: Copy>(
    reader: &mut BufReader<File>,
    actual_file_size: u64,
    data: &mut AlignedBoxWithSlice<T>,
    npts: &mut usize,
    dim: &mut usize,
    rounded_dim: &mut usize,
) -> ANNResult<()> {
    let tsize = size_of::<T>();
    *npts = reader.read_i32::<NativeEndian>()? as usize;
    *dim = reader.read_i32::<NativeEndian>()? as usize;
    *rounded_dim = round_up(*dim, 8);
    let npts = *npts;
    let dim = *dim;
    let rounded_dim = *rounded_dim;

    let expected_actual_file_size = npts * dim * tsize + 2 * size_of::<u32>();
    if actual_file_size != expected_actual_file_size as u64 {
        return Err(ANNError::FileSizeMismatch {
            message: "Error. File size mismatch".to_string(),
            actual_size: actual_file_size as usize,
            expected_actual_file_size,
        });
    }

    //let allocSize = npts * rounded_dim * mem::sizeof::<T>();
    let alloc_size = npts * rounded_dim;
    // allocating aligned memory of
    *data = AlignedBoxWithSlice::new(alloc_size, 8 * tsize).unwrap();
    let data = data.as_mut_slice();

    // done. Copying data to mem_aligned buffer...
    for i in 0..npts {
        let buf = data[i * rounded_dim..i * rounded_dim + dim].as_mut_ptr() as *mut u8;
        let buf = unsafe { std::slice::from_raw_parts_mut(buf, dim * tsize) };
        reader.read(buf)?;
    }

    Ok(())
}

pub fn load_aligned_bin<T: Copy>(
    bin_file: &str,
    data: &mut AlignedBoxWithSlice<T>,
    npts: &mut usize,
    dim: &mut usize,
    rounded_dim: &mut usize,
) -> ANNResult<()> {
    let reader = File::open(bin_file)?;
    let fsize = reader.metadata()?.file_size();
    let mut reader = BufReader::new(reader);
    load_aligned_bin_impl(&mut reader, fsize, data, npts, dim, rounded_dim)
}

pub fn load_truthset(
    bin_file: &str,
    ids: &mut Vec<u32>,
    dists: &mut Vec<f32>,
    npts: &mut usize,
    dim: &mut usize,
) -> ANNResult<()> {
    //let read_blk_size = 64 * 1024 * 1024;
    //cached_ifstream reader(bin_file, read_blk_size);
    let file = File::open(bin_file)?;
    let actual_file_size = file.metadata()?.file_size() as usize;

    let mut reader = BufReader::new(file);
    // Reading truthset file `bin_file` ...

    *npts = reader.read_i32::<NativeEndian>()? as usize;
    *dim = reader.read_i32::<NativeEndian>()? as usize;

    let npts = *npts;
    let dim = *dim;

    // 1 means truthset has ids and distances, 2 means
    let mut truthset_type = -1;

    // only ids, -1 is error
    let expected_file_size_with_dists = 2 * npts * dim * 4 + 2 * 4;
    if actual_file_size == expected_file_size_with_dists {
        truthset_type = 1;
    }

    let expected_file_size_just_ids = npts * dim * 4 + 2 * 4;
    if actual_file_size == expected_file_size_just_ids {
        truthset_type = 2;
    }

    if truthset_type == -1 {
        return Err(ANNError::FileSizeMismatch {
            message: r#"Error. File size mismatch. File should have bin format, with "
                  "npts followed by ngt followed by npts*ngt ids and optionally "
                  "followed by npts*ngt distance values; actual size: "#
                .to_string(),
            actual_size: expected_file_size_with_dists,
            expected_actual_file_size: expected_file_size_just_ids,
        });
    }

    *ids = vec![0; npts * dim];
    let buf =
        unsafe { std::slice::from_raw_parts_mut(ids.as_mut_ptr() as *mut u8, npts * dim * 4) };

    reader.read(buf);
    if truthset_type == 1 {
        *dists = vec![0.0; npts * dim];
        let buf = unsafe {
            std::slice::from_raw_parts_mut(
                dists.as_mut_ptr() as *mut u8,
                npts * dim * std::mem::size_of::<f32>(),
            )
        };
        reader.read(buf);
    }

    Ok(())
}

pub fn calculate_recall(
    num_queries: u32,
    gold_std: &Vec<u32>,
    gs_dist: &Vec<f32>,
    dim_gs: u32,
    our_results: &Vec<u32>,
    dim_or: u32,
    recall_at: u32,
) -> f64 {
    let dim_gs = dim_gs as usize;
    let dim_or = dim_or as usize;
    let num_queries = num_queries as usize;
    let recall_at = recall_at as usize;
    let mut total_recall = 0;

    for i in 0..num_queries {
        let mut tie_breaker = recall_at;
        if !gs_dist.is_empty() {
            tie_breaker = recall_at - 1;
            let gt_dist_vec = &gs_dist[dim_gs * i..];
            while tie_breaker < dim_gs && gt_dist_vec[tie_breaker] == gt_dist_vec[recall_at - 1] {
                tie_breaker += 1;
            }
        }

        let gt_vec = &gold_std[dim_gs * i..dim_gs * i + tie_breaker];
        let res_vec = &our_results[dim_or * i..dim_gs * i + recall_at];

        let gt: BTreeSet<u32> = gt_vec.iter().map(|e| *e).collect();

        // change to recall_at for recall k@k
        let res: BTreeSet<u32> = res_vec.iter().map(|e| *e).collect();

        // or dim_or for k@dim_or
        let mut cur_recall = 0;
        for v in &gt {
            if res.contains(v) {
                cur_recall += 1;
            }
        }

        total_recall += cur_recall;
    }

    (total_recall / num_queries) as f64 * (100.0f64 / recall_at as f64)
}

use std::time::Instant;

pub fn optimize_beamwidth<T, LabelT>(
    p_flash_index: &mut PQFlashIndex<T, LabelT>,
    tuning_sample: &[T],
    tuning_sample_num: usize,
    tuning_sample_aligned_dim: usize,
    l: u32,
    _nthreads: usize,
    start_bw: u32,
) -> u32
where
    T: Copy + Sync + Send + Default + Copy + Any + Mul + Into<f32> + From<f32>,
    LabelT: Sync + Send + FromStr + Default + Copy + Eq + Hash,
    [T]: FullPrecisionDistanceAny<T>,
{
    let mut cur_bw = start_bw;
    let mut max_qps = 0.0;
    let mut best_bw = start_bw;
    let mut stop_flag = false;

    while !stop_flag {
        let mut tuning_sample_result_ids_64 = vec![0u64; tuning_sample_num];
        let mut tuning_sample_result_dists = vec![0.0f32; tuning_sample_num];
        let mut stats = vec![QueryStats::default(); tuning_sample_num];

        let start_time = Instant::now();

        tuning_sample
            .chunks_exact(tuning_sample_aligned_dim)
            .enumerate()
            //.par_bridge()
            .for_each(|(i, sample)| {
                p_flash_index.cached_beam_search_1(
                    sample,
                    1,
                    l as u64,
                    &mut tuning_sample_result_ids_64[i..i + 1],
                    Some(&mut tuning_sample_result_dists[i..i + 1]),
                    cur_bw as u64,
                    false,
                    Some(&mut stats[i]),
                );
            });

        let duration = start_time.elapsed();
        let qps = tuning_sample_num as f64 / duration.as_secs_f64();

        let lat_999 = get_percentile_stats(&stats, 0.999, |stat: &QueryStats| stat.total_us);

        let mean_latency = get_mean_stats(&stats, |stat: &QueryStats| stat.total_us);

        if qps > max_qps && lat_999 < (15000.0 + mean_latency as f32 * 2.0) {
            max_qps = qps;
            best_bw = cur_bw;
            cur_bw = (cur_bw as f32 * 1.1).ceil() as u32;
        } else {
            stop_flag = true;
        }

        if cur_bw > 64 {
            stop_flag = true;
        }
    }

    best_bw
}
