use std::{
    any::Any,
    arch::x86_64::{_mm_prefetch, _MM_HINT_T1},
    fs::File,
    hash::Hash,
    io::{BufReader, Read, Seek, Write},
    ops::Mul,
    path::Path,
    slice::{from_raw_parts, from_raw_parts_mut},
    str::FromStr,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use byteorder::ReadBytesExt;
use hashbrown::{HashMap, HashSet};
use rand::{prelude::Distribution, seq::SliceRandom};
use vector::{FullPrecisionDistanceAny, Metric};

use crate::{
    common::{ANNError, ANNResult, AlignedBoxWithSlice},
    disk_search::aligned_file_reader::AlignedFileReader,
    index::{percentile_stats::QueryStats, utils::load_aligned_bin},
    model::{
        aggregate_coords, pq_dist_lookup, vertex::VertexAny, AlignedRead, ArcConcurrentBoxedQueue,
        FixedChunkPQTable, Neighbor, SSDThreadDataAny, ScratchStoreManager,
        WindowsAlignedFileReader, MAX_GRAPH_DEGREE, MAX_N_SECTOR_READS, SECTOR_LEN,
    },
    utils::{
        as_mut_slice, div_round_up, get_bin_metadata, is_floating_point, load_bin, round_up,
        METADATA_SIZE,
    },
};

const FULL_PRECISION_REORDER_MULTIPLIER: u64 = 3;

pub struct PQFlashIndex<T, LabelT>
where
    T: Default + Copy,
    [T]: FullPrecisionDistanceAny<T>,
{
    reader: WindowsAlignedFileReader,
    _max_node_len: u64,
    _nnodes_per_sector: u64, // 0 for multi-sector nodes, >0 for multi-node sectors
    _max_degree: u64,

    // Data used for searching with re-order vectors
    _ndims_reorder_vecs: u64,
    _reorder_data_start_sector: u64,
    _nvecs_per_sector: u64,

    metric: Metric,

    // used only for inner product search to re-scale the result value
    // (due to the pre-processing of base during index build)
    _max_base_norm: f32,

    // data info
    _num_points: u64,
    _num_frozen_points: u64,
    _frozen_location: u64,
    _data_dim: u64,
    _aligned_dim: u64,
    _disk_bytes_per_point: u64, // Number of bytes

    _disk_index_file: String,
    _node_visit_counter: Vec<(u32, u32)>,

    // PQ data
    data: Vec<u8>,
    _n_chunks: u64,
    _pq_table: FixedChunkPQTable,

    // distance comparator

    // for very large datasets: we use PQ even for the disk resident index
    _use_disk_index_pq: bool,
    _disk_pq_n_chunks: u64,
    _disk_pq_table: FixedChunkPQTable,

    // medoid/start info
    _medoids: Vec<u32>,
    _num_medoids: usize,
    _centroid_data: AlignedBoxWithSlice<f32>,

    // nhood_cache
    _nhood_cache_buf: Vec<u32>,
    _nhood_cache: HashMap<u32, (u32, Vec<u32>)>,

    // coord_cache
    _coord_cache_buf: AlignedBoxWithSlice<T>,
    _coord_cache: HashMap<u32, Vec<T>>,

    // thread-specific scratch
    _thread_data: ArcConcurrentBoxedQueue<SSDThreadDataAny<T>>,
    _max_nthreads: u64,
    _load_flag: bool,
    _count_visited_nodes: bool,
    _reorder_data_exists: bool,
    _reoreder_data_offset: u64,

    // filter support
    _pts_to_label_offsets: Vec<u32>,
    _pts_to_label_counts: Vec<u32>,
    _pts_to_labels: Vec<LabelT>,
    _filter_to_medoid_ids: HashMap<LabelT, Vec<u32>>,
    _use_universal_label: bool,
    _universal_filter_label: LabelT,
    _dummy_pts: HashSet<u32>,
    _has_dummy_pts: HashSet<u32>,
    _dummy_to_real_map: HashMap<u32, u32>,
    _real_to_dummy_map: HashMap<u32, Vec<u32>>,
    _label_map: HashMap<String, LabelT>,
}

impl<T, LabelT> PQFlashIndex<T, LabelT>
where
    T: Any + Default + Copy + Mul + Into<f32> + From<f32> + Send + Sync,
    LabelT: FromStr + Default + Copy + Eq + Hash,
    [T]: FullPrecisionDistanceAny<T>,
{
    pub fn new(file_reader: WindowsAlignedFileReader, metric: Metric) -> Self {
        if metric == Metric::InnerProduct || metric == Metric::Cosine {
            let float_point = is_floating_point::<T>();
            if float_point {
                // Since data is floating point, we assume that it has been appropriately pre-processed
                // (normalization for cosine, and convert-to-l2 by adding extra dimension for MIPS). So we
                // shall invoke an l2 distance function.
                //metric_to_invoke = Metric::L2;
            } else {
                // WARNING: Cannot normalize integral data types This may result in erroneous results or poor recall
                // Consider using L2 distance with integral data types
            }
        }

        Self {
            reader: file_reader,
            _max_node_len: 0,
            _nnodes_per_sector: 0,
            _max_degree: 0,
            _ndims_reorder_vecs: 0,
            _reorder_data_start_sector: 0,
            _nvecs_per_sector: 0,
            metric: Metric::L2,
            _max_base_norm: 0.0,
            _num_points: 0,
            _num_frozen_points: 0,
            _frozen_location: 0,
            _data_dim: 0,
            _aligned_dim: 0,
            _disk_bytes_per_point: 0,
            _disk_index_file: String::new(),
            _node_visit_counter: Vec::new(),
            data: vec![],
            _n_chunks: 0,
            _pq_table: FixedChunkPQTable::default(),
            _use_disk_index_pq: false,
            _disk_pq_n_chunks: 0,
            _disk_pq_table: FixedChunkPQTable::default(),
            _medoids: vec![],
            _num_medoids: 0,
            _centroid_data: AlignedBoxWithSlice::new(0, 1).unwrap(),
            _nhood_cache_buf: vec![],
            _nhood_cache: HashMap::new(),
            _coord_cache_buf: AlignedBoxWithSlice::new(0, 1).unwrap(),
            _coord_cache: HashMap::new(),
            _thread_data: ArcConcurrentBoxedQueue::new(),
            _max_nthreads: 0,
            _load_flag: false,
            _count_visited_nodes: false,
            _reorder_data_exists: false,
            _reoreder_data_offset: 0,
            _pts_to_label_offsets: vec![],
            _pts_to_label_counts: vec![],
            _pts_to_labels: vec![],
            _filter_to_medoid_ids: HashMap::new(),
            _use_universal_label: false,
            _universal_filter_label: LabelT::default(),
            _dummy_pts: HashSet::new(),
            _has_dummy_pts: HashSet::new(),
            _dummy_to_real_map: HashMap::new(),
            _real_to_dummy_map: HashMap::new(),
            _label_map: HashMap::new(),
        }
    }

    fn drop(&mut self) {
        if self._load_flag {
            println!("Clearing scratch");
            self.reader.deregister_all_threads();
            self.reader.close();
        }
    }

    pub fn compare<U>(&self, v1: &[U], v2: &[U]) -> f32
    where
        [U]: FullPrecisionDistanceAny<U>,
    {
        let a: VertexAny<'_, U> = VertexAny::<U>::new(v1, 1);
        let b: VertexAny<'_, U> = VertexAny::<U>::new(v2, 2);
        let cur_expanded_dist = a.compare(&b, self.metric);

        cur_expanded_dist
    }

    pub fn get_node_sector(&self, node_id: u64) -> u64 {
        1 + if self._nnodes_per_sector > 0 {
            node_id / self._nnodes_per_sector
        } else {
            node_id * div_round_up(self._max_node_len, SECTOR_LEN as u64)
        }
    }

    pub fn offset_to_node_nhood(&self, node_buf: *mut u8) -> *mut u32 {
        unsafe { node_buf.add(self._disk_bytes_per_point as usize) as *mut u32 }
    }

    pub fn offset_to_node_coords(&self, node_buf: *mut u8) -> *mut T {
        node_buf as *mut T
    }

    pub fn setup_thread_data(&mut self, nthreads: u64, visited_reserve: u64) {
        println!(
            "Setting up thread-specific contexts for nthreads: {}",
            nthreads
        );

        let thread_data = Mutex::new(self._thread_data.clone());

        // Use Arc<Mutex<WindowsAlignedFileReader>> for thread-safe mutable access
        let reader = Arc::new(Mutex::new(&self.reader));

        (0..nthreads).into_iter().for_each(|thread| {
            let mut data: Box<SSDThreadDataAny<T>> = Box::new(
                SSDThreadDataAny::new(self._aligned_dim as usize, visited_reserve as usize, true)
                    .unwrap(),
            );

            let mut reader_guard = reader.lock().unwrap();
            reader_guard.register_thread();
            let ctx = reader_guard.get_ctx().unwrap();

            let data_guard = thread_data.lock().unwrap();
            data.io_context = Some(ctx);
            data_guard.push(data);
        });

        self._load_flag = true;
    }

    pub fn read_nodes_vec(
        &mut self,
        node_ids: &[u32],
        coord_buffers: &mut [Vec<T>],
        nbr_buffers: &mut [(u32, Vec<u32>)],
    ) -> ANNResult<Vec<bool>> {
        //self.read_nodes(node_ids, coord_buffers, nbr_buffers);
        let mut coord_slices: Vec<&[T]> = coord_buffers.iter_mut().map(|v| v.as_slice()).collect();
        // Convert Vec<u32> to &mut [(u32, &[u32])]
        let mut nbr_slices: Vec<(u32, &[u32])> = nbr_buffers
            .iter_mut()
            .map(|(num, v)| (*num, v.as_slice()))
            .collect();
        self.read_nodes(node_ids, &mut coord_slices, &mut nbr_slices)
    }

    pub fn read_nodes(
        &mut self,
        node_ids: &[u32],
        coord_buffers: &mut [&[T]],
        nbr_buffers: &mut [(u32, &[u32])],
    ) -> ANNResult<Vec<bool>> {
        let mut read_reqs = Vec::new();
        let retval = vec![true; node_ids.len()];

        let num_sectors = if self._nnodes_per_sector > 0 {
            1
        } else {
            div_round_up(self._max_node_len, SECTOR_LEN as u64)
        };

        let single_len = num_sectors as usize * SECTOR_LEN;
        let buf_size = node_ids.len() * single_len;
        let mut buf: AlignedBoxWithSlice<u8> = AlignedBoxWithSlice::new(buf_size, SECTOR_LEN)?;

        // create slice from buf
        let aligned_buf = buf.as_mut_slice();

        // create read requests
        for (i, &node_id) in node_ids.iter().enumerate() {
            let start = i * single_len;
            let offset = self.get_node_sector(node_id as u64) * SECTOR_LEN as u64;
            let ubuf = &aligned_buf[start..start + single_len];
            let read: AlignedRead<'_, u8> = AlignedRead::new(offset, ubuf)?;
            read_reqs.push(read);
        }

        // borrow thread data and issue reads
        let mut manager =
            ScratchStoreManager::new(self._thread_data.clone(), Duration::from_millis(1))?;
        let this_thread_data = manager.scratch_space().unwrap();
        let ctx = this_thread_data.io_context.as_ref();
        self.reader.read(&mut read_reqs, ctx);

        // copy reads into buffers
        for i in 0..read_reqs.len() {
            let offset = if self._nnodes_per_sector == 0 {
                0
            } else {
                (node_ids[i] as u64 % self._nnodes_per_sector) * self._max_node_len
            } as usize;

            let node_buf =
                &read_reqs[i].aligned_buf()[offset..offset + self._disk_bytes_per_point as usize];
            let tbuf = node_buf.as_ptr() as *mut T;
            let tbuf = unsafe {
                std::slice::from_raw_parts(
                    tbuf,
                    self._disk_bytes_per_point as usize / size_of::<T>(),
                )
            };

            as_mut_slice(coord_buffers[i]).copy_from_slice(tbuf);

            let offset2 = self._disk_bytes_per_point as usize / size_of::<T>();
            let node_nhood = node_buf[offset2..offset2 + 4].as_ptr() as *const u32;
            let num_nbrs = unsafe { *node_nhood } as usize;
            nbr_buffers[i].0 = num_nbrs as u32;

            let uslice = unsafe {
                from_raw_parts(
                    node_buf[offset2 + 4..offset2 + 4 + num_nbrs * 4].as_ptr() as *mut u32,
                    num_nbrs,
                )
            };
            as_mut_slice(nbr_buffers[i].1).copy_from_slice(uslice);
        }

        Ok(retval)
    }

    pub fn load_cache_list(&mut self, node_list: &[u32]) -> ANNResult<()> {
        println!("Loading the cache list into memory..");
        let num_cached_nodes = node_list.len();

        // Allocate space for neighborhood cache
        let size = num_cached_nodes * (self._max_degree as usize + 1);
        self._nhood_cache_buf = vec![0; size];

        // Allocate space for coordinate cache
        let coord_cache_buf_len = num_cached_nodes * self._aligned_dim as usize;

        // Allocate space for coordinate cache and get a mutable slice reference
        let coord_cache_buf =
            AlignedBoxWithSlice::new(coord_cache_buf_len, 8 * std::mem::size_of::<T>())?;

        self._coord_cache_buf = coord_cache_buf;

        let coord_cache_buf_ref = self._coord_cache_buf.as_slice().to_vec();

        const BLOCK_SIZE: usize = 8;
        let num_blocks = (num_cached_nodes + BLOCK_SIZE - 1) / BLOCK_SIZE;
        for block in 0..num_blocks {
            let start_idx = block * BLOCK_SIZE;
            let end_idx = std::cmp::min(num_cached_nodes, (block + 1) * BLOCK_SIZE);

            // Prepare buffers for reading
            let mut nodes_to_read = Vec::new();
            let mut coord_buffers: Vec<&[T]> = Vec::new();
            let mut nbr_buffers: Vec<(u32, Vec<u32>)> = Vec::new();
            for node_idx in start_idx..end_idx {
                nodes_to_read.push(node_list[node_idx]);
                coord_buffers.push(
                    &coord_cache_buf_ref[node_idx * self._aligned_dim as usize
                        ..(node_idx + 1) * self._aligned_dim as usize],
                );
                // Copy the slice into a temporary Vec<u32> to avoid borrowing self._nhood_cache_buf
                let slice_start = node_idx * (self._max_degree + 1) as usize;
                let slice_end = (node_idx + 1) * (self._max_degree + 1) as usize;
                let buf_vec = self._nhood_cache_buf[slice_start..slice_end].to_vec();
                nbr_buffers.push((0, buf_vec));
            }

            // Prepare references for read_nodes
            let mut coord_buffers_ref: Vec<&[T]> =
                coord_buffers.iter_mut().map(|buf| &**buf as &[T]).collect();
            let mut nbr_buffers_ref: Vec<(u32, &[u32])> = nbr_buffers
                .iter()
                .map(|(num, buf)| (*num, buf.as_slice()))
                .collect();

            // Issue the reads
            let read_status = self.read_nodes(
                &nodes_to_read,
                &mut coord_buffers_ref[..],
                &mut nbr_buffers_ref[..],
            )?;

            // Insert into cache
            for i in 0..read_status.len() {
                if read_status[i] {
                    self._coord_cache
                        .insert(nodes_to_read[i], coord_buffers[i].to_vec());

                    self._nhood_cache.insert(
                        nodes_to_read[i],
                        (nbr_buffers[i].0, nbr_buffers[i].1.to_vec()),
                    );
                }
            }
        }
        println!("..done.");

        Ok(())
    }

    pub fn generate_cache_list_from_sample_queries(
        &mut self,
        sample_bin: &str,
        l_search: u64,
        beamwidth: u64,
        num_nodes_to_cache: u64,
        nthreads: u32,
        node_list: &mut Vec<u32>,
    ) -> ANNResult<()> {
        if num_nodes_to_cache >= self._num_points {
            node_list.resize(self._num_points as usize, 0);
            for i in 0..self._num_points {
                node_list[i as usize] = i as u32;
            }
            return Ok(());
        }

        self._count_visited_nodes = true;
        self._node_visit_counter.clear();
        self._node_visit_counter
            .resize(self._num_points as usize, (0, 0));
        for i in 0..self._node_visit_counter.len() {
            self._node_visit_counter[i] = (i as u32, 0);
        }

        let mut samples: AlignedBoxWithSlice<T> = AlignedBoxWithSlice::new(0, 0)?;
        let mut sample_num: usize = 0;
        let mut sample_dim: usize = 0;
        let mut sample_aligned_dim: usize = 0;

        if Path::new(sample_bin).exists() {
            load_aligned_bin::<T>(
                sample_bin,
                &mut samples,
                &mut sample_num,
                &mut sample_dim,
                &mut sample_aligned_dim,
            );
        } else {
            eprintln!("Sample bin file not found. Not generating cache.");
            return Ok(());
        }

        let mut tmp_result_ids_64 = vec![0u64; sample_num as usize];
        let mut tmp_result_dists = vec![0.0f32; sample_num as usize];
        let mut filtered_search = false;
        let mut random_query_filters = vec![LabelT::default(); sample_num as usize];

        if !self._filter_to_medoid_ids.is_empty() {
            filtered_search = true;
            self.generate_random_labels(&mut random_query_filters, sample_num as u32, nthreads);
        }

        let samples = samples.as_slice();

        (0..sample_num as i64).into_iter().for_each(|i| {
            let label_for_search = random_query_filters[i as usize];
            self.cached_beam_search_2(
                &samples[(i as usize * sample_aligned_dim as usize)..],
                1,
                l_search,
                &mut tmp_result_ids_64[i as usize..],
                Some(&mut tmp_result_dists[i as usize..]),
                beamwidth,
                filtered_search,
                label_for_search,
                false,
                None,
            );
        });

        self._node_visit_counter.sort_by(|a, b| b.1.cmp(&a.1));
        node_list.clear();
        node_list.shrink_to_fit();
        let num_nodes_to_cache =
            std::cmp::min(num_nodes_to_cache, self._node_visit_counter.len() as u64);
        node_list.reserve(num_nodes_to_cache as usize);
        for i in 0..num_nodes_to_cache {
            node_list.push(self._node_visit_counter[i as usize].0);
        }
        self._count_visited_nodes = false;

        Ok(())
    }

    pub fn cache_bfs_levels(
        &mut self,
        num_nodes_to_cache: u64,
        node_list: &mut Vec<u32>,
        shuffle: bool,
    ) -> ANNResult<()> {
        let mut rng = rand::thread_rng();
        let mut node_set = HashSet::new();

        let tenp_nodes = (self._num_points as f64 * 0.1).round() as u64;
        let num_nodes_to_cache = if num_nodes_to_cache > tenp_nodes {
            println!(
                "Reducing nodes to cache from: {} to: {}(10 percent of total nodes:{})",
                num_nodes_to_cache, tenp_nodes, self._num_points
            );
            if tenp_nodes == 0 {
                1
            } else {
                tenp_nodes
            }
        } else {
            num_nodes_to_cache
        };
        println!("Caching {}...", num_nodes_to_cache);

        let mut cur_level = HashSet::new();
        let mut prev_level = HashSet::new();

        for miter in 0..self._num_medoids {
            if cur_level.len() >= num_nodes_to_cache as usize {
                break;
            }
            cur_level.insert(self._medoids[miter as usize]);
        }

        if !self._filter_to_medoid_ids.is_empty() && cur_level.len() < num_nodes_to_cache as usize {
            for x in self._filter_to_medoid_ids.values() {
                for &y in x {
                    cur_level.insert(y);
                    if cur_level.len() == num_nodes_to_cache as usize {
                        break;
                    }
                }
                if cur_level.len() == num_nodes_to_cache as usize {
                    break;
                }
            }
        }

        let mut lvl = 1;
        let mut prev_node_set_size = 0;
        while node_set.len() + cur_level.len() < num_nodes_to_cache as usize
            && !cur_level.is_empty()
        {
            std::mem::swap(&mut prev_level, &mut cur_level);
            cur_level.clear();

            let mut nodes_to_expand = Vec::new();
            for &id in prev_level.iter() {
                if !node_set.contains(&id) {
                    node_set.insert(id);
                    nodes_to_expand.push(id);
                }
            }

            if shuffle {
                nodes_to_expand.shuffle(&mut rng);
            } else {
                nodes_to_expand.sort();
            }

            print!("Level: {}", lvl);
            std::io::stdout().flush().unwrap();
            let mut finish_flag = false;

            const BLOCK_SIZE: usize = 1024;
            let nblocks = (nodes_to_expand.len() + BLOCK_SIZE - 1) / BLOCK_SIZE;
            for block in 0..nblocks {
                if finish_flag {
                    break;
                }
                print!(".");
                std::io::stdout().flush().unwrap();
                let start = block * BLOCK_SIZE;
                let end = std::cmp::min((block + 1) * BLOCK_SIZE, nodes_to_expand.len());

                let mut nodes_to_read = Vec::new();
                let mut coord_buffers = vec![vec![]; end - start];
                let mut nbr_buffers = Vec::new();

                for cur_pt in start..end {
                    nodes_to_read.push(nodes_to_expand[cur_pt]);
                    nbr_buffers.push((0, vec![0u32; self._max_degree as usize + 1]));
                }

                let read_status =
                    self.read_nodes_vec(&nodes_to_read, &mut coord_buffers, &mut nbr_buffers)?;

                for i in 0..read_status.len() {
                    if !read_status[i] {
                        continue;
                    }
                    let nnbrs = nbr_buffers[i].0;
                    let nbrs = &nbr_buffers[i].1;

                    for j in 0..nnbrs as usize {
                        if finish_flag {
                            break;
                        }
                        if !node_set.contains(&nbrs[j]) {
                            cur_level.insert(nbrs[j]);
                        }
                        if cur_level.len() + node_set.len() >= num_nodes_to_cache as usize {
                            finish_flag = true;
                        }
                    }
                }
            }

            println!(
                ". #nodes: {}, #nodes thus far: {}",
                node_set.len() - prev_node_set_size,
                node_set.len()
            );
            prev_node_set_size = node_set.len();
            lvl += 1;
        }

        assert!(
            node_set.len() + cur_level.len() == num_nodes_to_cache as usize || cur_level.is_empty()
        );

        node_list.clear();
        node_list.reserve(node_set.len() + cur_level.len());
        for &node in node_set.iter() {
            node_list.push(node);
        }
        for &node in cur_level.iter() {
            node_list.push(node);
        }

        println!(
            "Level: {}. #nodes: {}, #nodes thus far: {}",
            lvl,
            node_list.len() - prev_node_set_size,
            node_list.len()
        );
        println!("done");

        Ok(())
    }

    pub fn use_medoids_data_as_centroids(&mut self) -> ANNResult<()> {
        self._centroid_data =
            AlignedBoxWithSlice::new(self._num_medoids * self._aligned_dim as usize, 32)?;

        println!(
            "Loading centroid data from medoids vector data of {} medoid(s)",
            self._num_medoids
        );

        let mut nodes_to_read = Vec::new();
        let mut medoid_bufs = Vec::new();
        let mut nbr_bufs = Vec::new();

        for cur_m in 0..self._num_medoids {
            nodes_to_read.push(self._medoids[cur_m as usize]);
            medoid_bufs.push(vec![T::default(); self._data_dim as usize]);
            nbr_bufs.push((0, vec![]));
        }

        let read_status = self.read_nodes_vec(&nodes_to_read, &mut medoid_bufs, &mut nbr_bufs)?;
        let centroid_data = self._centroid_data.as_mut_slice();

        for cur_m in 0..self._num_medoids {
            if !read_status[cur_m as usize] {
                panic!("Unable to read a medoid");
            }
            if !self._use_disk_index_pq {
                for i in 0..self._data_dim as usize {
                    centroid_data[cur_m * self._aligned_dim as usize + i] =
                        medoid_bufs[cur_m][i].into();
                }
            } else {
                let inp = medoid_bufs[cur_m].as_ptr() as *const u8;
                let inp = unsafe {
                    std::slice::from_raw_parts(inp, medoid_bufs[cur_m].len() * size_of::<T>())
                };
                let copy_slice = self._disk_pq_table.inflate_vector(inp)?;
                let offset = cur_m * self._aligned_dim as usize;
                centroid_data[offset..offset + copy_slice.len()].copy_from_slice(&copy_slice);
            }
        }

        Ok(())
    }

    pub fn generate_random_labels(
        &self,
        labels: &mut Vec<LabelT>,
        num_labels: u32,
        _nthreads: u32,
    ) {
        let mut rng = rand::thread_rng();
        labels.clear();
        labels.resize(num_labels as usize, LabelT::default());

        let num_total_labels = self._pts_to_label_offsets[self._num_points as usize - 1]
            + self._pts_to_label_counts[self._num_points as usize - 1];
        if num_total_labels == 0 {
            eprintln!("No labels found in data. Not sampling random labels");
            panic!("No labels found in data");
        }
        let dist = rand::distributions::Uniform::new(0, num_total_labels - 1);

        (0..num_labels as i64).into_iter().for_each(|i| {
            let rnd_loc = dist.sample(&mut rng);
            labels[i as usize] = self._pts_to_labels[rnd_loc as usize];
        });
    }

    pub fn load_label_map(
        &mut self,
        map_reader: &mut dyn std::io::BufRead,
    ) -> HashMap<String, LabelT> {
        let mut string_to_int_mp = HashMap::new();
        let mut line = String::new();
        while map_reader.read_line(&mut line).unwrap() > 0 {
            let mut parts = line.trim().split('\t');
            if let (Some(label_str), Some(token)) = (parts.next(), parts.next()) {
                let token_as_num = token.parse::<LabelT>().unwrap_or(LabelT::default());
                string_to_int_mp.insert(label_str.to_string(), token_as_num);
            }
            line.clear();
        }
        string_to_int_mp
    }

    pub fn get_converted_label(&self, filter_label: &str) -> LabelT {
        if let Some(label) = self._label_map.get(filter_label) {
            return *label;
        }
        if self._use_universal_label {
            return self._universal_filter_label;
        }
        eprintln!("Unable to find label in the Label Map");
        panic!("Label not found");
    }

    pub fn reset_stream_for_reading(&self, infile: &mut File) {
        infile.seek(std::io::SeekFrom::Start(0)).unwrap();
    }

    pub fn get_label_file_metadata(&self, file_content: &str) -> (u32, u32) {
        let mut num_pts = 0;
        let mut num_total_labels = 0;

        for line in file_content.lines() {
            num_pts += 1;
            num_total_labels += line.split(',').count();
        }

        println!(
            "Labels file metadata: num_points: {}, #total_labels: {}",
            num_pts, num_total_labels
        );
        (num_pts, num_total_labels as u32)
    }

    pub fn point_has_label(&self, point_id: u32, label_id: LabelT) -> bool {
        let start_vec = self._pts_to_label_offsets[point_id as usize];
        let num_lbls = self._pts_to_label_counts[point_id as usize];
        self._pts_to_labels[start_vec as usize..(start_vec + num_lbls) as usize].contains(&label_id)
    }

    pub fn parse_label_file(&mut self, infile: &mut File) -> ANNResult<u64> {
        let mut buffer = String::new();
        infile.read_to_string(&mut buffer)?;

        let (num_pts_in_label_file, num_total_labels) = self.get_label_file_metadata(&buffer);

        self._pts_to_label_offsets = vec![0; num_pts_in_label_file as usize];
        self._pts_to_label_counts = vec![0; num_pts_in_label_file as usize];
        self._pts_to_labels = vec![LabelT::default(); num_total_labels as usize];
        let mut labels_seen_so_far = 0usize;

        for (line_cnt, line) in buffer.lines().enumerate() {
            self._pts_to_label_offsets[line_cnt] = labels_seen_so_far as u32;
            let mut num_lbls_in_cur_pt = 0;

            for label_str in line.split(',') {
                let token_as_num = label_str.parse::<LabelT>().unwrap_or(LabelT::default());

                self._pts_to_labels[labels_seen_so_far] = token_as_num;
                labels_seen_so_far += 1;
                num_lbls_in_cur_pt += 1;
            }

            self._pts_to_label_counts[line_cnt] = num_lbls_in_cur_pt;
            if num_lbls_in_cur_pt == 0 {
                println!("No label found for point {}", line_cnt);
                panic!("Invalid label file");
            }
        }

        self.reset_stream_for_reading(infile);
        Ok(buffer.lines().count() as u64)
    }

    pub fn set_universal_label(&mut self, label: LabelT) {
        self._use_universal_label = true;
        self._universal_filter_label = label;
    }

    pub fn load(&mut self, num_threads: u32, index_prefix: &str) -> ANNResult<i32> {
        let pq_table_bin = format!("{}_pq_pivots.bin", index_prefix);
        let pq_compressed_vectors = format!("{}_pq_compressed.bin", index_prefix);
        let disk_index_file = format!("{}_disk.index", index_prefix);
        self.load_from_separate_paths(
            num_threads,
            &disk_index_file,
            &pq_table_bin,
            &pq_compressed_vectors,
        )
    }

    pub fn load_from_separate_paths(
        &mut self,
        num_threads: u32,
        index_filepath: &str,
        pivots_filepath: &str,
        compressed_filepath: &str,
    ) -> ANNResult<i32> {
        let pq_table_bin = pivots_filepath.to_string();
        let pq_compressed_vectors = compressed_filepath.to_string();
        let disk_index_file = index_filepath.to_string();
        let medoids_file = format!("{}_medoids.bin", disk_index_file);
        let centroids_file = format!("{}_centroids.bin", disk_index_file);
        let labels_file = format!("{}_labels.txt", disk_index_file);
        let labels_to_medoids = format!("{}_labels_to_medoids.txt", disk_index_file);
        let dummy_map_file = format!("{}_dummy_map.txt", disk_index_file);
        let labels_map_file = format!("{}_labels_map.txt", disk_index_file);
        let univ_label_file = format!("{}_universal_label.txt", disk_index_file);
        let disk_pq_pivots_path = format!("{}_pq_pivots.bin", disk_index_file);
        let norm_file = format!("{}_max_base_norm.bin", disk_index_file);

        self._disk_index_file = disk_index_file.clone();

        //let mut num_pts_in_label_file = 0;
        let (pq_file_num_centroids, pq_file_dim) =
            get_bin_metadata(&pq_table_bin, METADATA_SIZE as u64)?;

        if pq_file_num_centroids != 256 {
            return Err(ANNError::PQError {
                err: "Error. Number of PQ centroids is not 256. Exiting.".to_string(),
            });
        }

        self._data_dim = pq_file_dim;
        self._disk_bytes_per_point = self._data_dim * std::mem::size_of::<T>() as u64;
        self._aligned_dim = round_up(pq_file_dim, 8);

        let npts_u64;
        let nchunks_u64;

        (self.data, npts_u64, nchunks_u64) = load_bin::<u8>(&pq_compressed_vectors, 0)?;

        self._num_points = npts_u64;
        self._n_chunks = nchunks_u64;

        // Load labels if exists

        if Path::new(&labels_file).exists() {
            let mut infile = File::open(&labels_file).unwrap();
            let num_pts_in_label_file = self.parse_label_file(&mut infile)?;
            assert_eq!(num_pts_in_label_file, self._num_points);

            let mut map_reader = BufReader::new(File::open(&labels_map_file)?);
            self._label_map = self.load_label_map(&mut map_reader);

            if Path::new(&labels_to_medoids).exists() {
                let mut medoid_stream = BufReader::new(File::open(&labels_to_medoids)?);
                self.load_labels_to_medoids(&mut medoid_stream);
            }

            if Path::new(&univ_label_file).exists() {
                let mut univ_reader = BufReader::new(File::open(&univ_label_file)?);
                self.load_universal_label(&mut univ_reader);
            }

            if Path::new(&dummy_map_file).exists() {
                let mut dummy_reader = BufReader::new(File::open(&dummy_map_file)?);
                self.load_dummy_map(&mut dummy_reader);
            }
        }

        // Load PQ centroids

        self._pq_table
            .load_pq_centroid_bin(&pq_table_bin, nchunks_u64 as usize);

        // Load disk PQ if exists
        if Path::new(&disk_pq_pivots_path).exists() {
            self._use_disk_index_pq = true;
            self._disk_pq_table
                .load_pq_centroid_bin(&disk_pq_pivots_path, 0);

            self._disk_pq_n_chunks = self._disk_pq_table.get_num_chunks() as u64;
            self._disk_bytes_per_point = self._disk_pq_n_chunks;
        }

        // load disk index file
        let medoid_id_on_file = self.load_disk_index_metadata(&Path::new(&disk_index_file))?;

        // open AlignedFileReader handle to index_file
        let index_fname = disk_index_file;
        self.reader.open(&index_fname);

        // Setup thread data and return
        self.setup_thread_data(num_threads as u64, 4096);
        self._max_nthreads = num_threads as u64;

        // Load medoids and centroids
        if Path::new(&medoids_file).exists() {
            let (medoids, num_medoids, tmp_dim) = load_bin::<u32>(&medoids_file, 0)?;
            self._medoids = medoids;
            self._num_medoids = num_medoids as usize;

            if tmp_dim != 1 {
                return Err(ANNError::Other {
                    err:
                        "Error loading medoids file. Expected bin format of m times 1 vector of u32"
                            .to_string(),
                });
            }

            if Path::new(&centroids_file).exists() {
                let mut npts: usize = 0;
                let mut dim: usize = 0;
                let mut rounded_dim: usize = 0;
                load_aligned_bin::<f32>(
                    &centroids_file,
                    &mut self._centroid_data,
                    &mut npts,
                    &mut dim,
                    &mut rounded_dim,
                )?;
            } else {
                self.use_medoids_data_as_centroids()?;
            }
        } else {
            self._num_medoids = 1;
            self._medoids = vec![medoid_id_on_file];
            self.use_medoids_data_as_centroids()?;
        }

        // Load max base norm if exists and metric is inner product
        if self.metric == Metric::InnerProduct {
            if Path::new(&norm_file).exists() {
                let (norm_val, _, _) = load_bin::<f32>(&norm_file, 0)?;
                self._max_base_norm = norm_val[0];
            }
        }

        Ok(0)
    }

    /// load metadata from disk index
    pub fn load_disk_index_metadata(&mut self, disk_index_file: &Path) -> ANNResult<u32> {
        // open index_file for read
        let mut index_metadata = BufReader::new(File::open(disk_index_file)?);

        // read metadata header info

        let _nr = index_metadata.read_u32::<byteorder::LittleEndian>()?;
        let _nc = index_metadata.read_u32::<byteorder::LittleEndian>()?;

        // read node and dims
        let disk_nnodes = index_metadata.read_u64::<byteorder::LittleEndian>()?;
        let _disk_ndims = index_metadata.read_u64::<byteorder::LittleEndian>()?;

        // verify that file size agrees with metadata info
        if disk_nnodes as u64 != self._num_points {
            println!(
                "Mismatch in #points for compressed data file and disk index file: {} vs {}",
                disk_nnodes, self._num_points
            );
            return Err(ANNError::Other {
                err: "Node count mismatch".to_string(),
            });
        }

        // read index structure info
        let medoid_id_on_file: u64 = index_metadata.read_u64::<byteorder::LittleEndian>()?;
        self._max_node_len = index_metadata.read_u64::<byteorder::LittleEndian>()?;
        self._nnodes_per_sector = index_metadata.read_u64::<byteorder::LittleEndian>()?;

        // calculate max_degree
        self._max_degree =
            ((self._max_node_len - self._disk_bytes_per_point) / size_of::<u32>() as u64) - 1;

        // verify max degree
        if self._max_degree > MAX_GRAPH_DEGREE as u64 {
            return Err(ANNError::Other {
                err: format!(
                    "Error loading index. Ensure that max graph degree (R) does not exceed {}",
                    MAX_GRAPH_DEGREE
                )
                .into(),
            });
        }

        // handle frozen data
        self._num_frozen_points = index_metadata.read_u64::<byteorder::LittleEndian>()?;
        let file_frozen_id = index_metadata.read_u64::<byteorder::LittleEndian>()?;
        if self._num_frozen_points == 1 {
            self._frozen_location = file_frozen_id;
            println!(
                "Detected frozen point in index at location {}. Will not output it at search time.",
                self._frozen_location
            );
        }

        // handle reorder data
        self._reorder_data_exists = index_metadata.read_u64::<byteorder::LittleEndian>()? != 0;
        if self._reorder_data_exists {
            if !self._use_disk_index_pq {
                return Err(ANNError::Other {
                    err: "Reordering is designed for use with disk PQ compression option".into(),
                });
            }
            self._reorder_data_start_sector =
                index_metadata.read_u64::<byteorder::LittleEndian>()?;
            self._ndims_reorder_vecs = index_metadata.read_u64::<byteorder::LittleEndian>()?;
            self._nvecs_per_sector = index_metadata.read_u64::<byteorder::LittleEndian>()?;
        }

        // print metadata info
        println!("Disk-Index File Meta-data: ");
        println!("  # nodes per sector: {}", self._nnodes_per_sector);
        println!("  max node len (bytes): {}", self._max_node_len);
        println!("  max node degree: {}", self._max_degree);

        Ok(medoid_id_on_file as u32)
    }

    /// Loads labels to medoids mapping from a stream.
    /// Each line in the stream is expected to be in the format: `label,medoid1,medoid2,...`
    /// The first token is the label, and the rest are medoid IDs.
    ///
    /// # Arguments
    /// * `medoid_stream` - A stream containing the labels and medoids data.
    ///
    /// # Panics
    /// Panics if there is an error reading the stream or parsing the data.
    pub fn load_labels_to_medoids(
        &mut self,
        medoid_stream: impl std::io::BufRead,
    ) -> ANNResult<()> {
        self._filter_to_medoid_ids.clear();

        for line in medoid_stream.lines() {
            let line = line.expect("Failed to read line from medoid stream");
            let tokens = line.split(',');
            let mut cnt = 0;
            let mut medoids = Vec::new();
            let mut label: LabelT = LabelT::default();

            for token in tokens {
                if cnt == 0 {
                    label = token.parse().map_err(|_err| ANNError::Other {
                        err: "parse error".to_string(),
                    })?;
                } else {
                    let medoid: u32 = token.parse().expect("Failed to parse medoid ID");
                    medoids.push(medoid);
                }
                cnt += 1;
            }

            self._filter_to_medoid_ids.insert(label, medoids);
        }

        Ok(())
    }

    /// Loads the universal label from a reader (e.g., a file or stream).
    /// The label is read as a string and then parsed into a numeric `LabelT` type.
    /// Finally, the parsed label is set as the universal label via `set_universal_label`.
    ///
    /// # Arguments
    /// * `universal_label_reader` - A reader implementing the `std::io::Read` trait (e.g., a file or buffer).
    ///
    /// # Panics
    /// Panics if reading or parsing the label fails.
    pub fn load_universal_label(&mut self, universal_label_reader: &mut impl std::io::BufRead) {
        let mut univ_label = String::new();
        universal_label_reader
            .read_to_string(&mut univ_label)
            .expect("Failed to read universal label");

        // Trim whitespace (e.g., newlines) from the label
        let univ_label = univ_label.trim();

        // Parse the label into `LabelT` (assumes `LabelT` can be parsed from a string)
        let label_as_num: LabelT = match univ_label.parse() {
            Ok(num) => num,
            Err(_) => panic!("Failed to parse universal label"),
        };

        // Set the universal label
        self.set_universal_label(label_as_num);
    }

    /// Loads a dummy-to-real ID mapping from a stream.
    /// Each line in the stream is expected to be in the format: `dummy_id,real_id`.
    /// The function populates the following structures:
    /// - `_dummy_pts`: A set of dummy IDs.
    /// - `_has_dummy_pts`: A set of real IDs that have dummy mappings.
    /// - `_dummy_to_real_map`: A mapping from dummy IDs to real IDs.
    /// - `_real_to_dummy_map`: A mapping from real IDs to a list of dummy IDs.
    ///
    /// # Arguments
    /// * `dummy_map_stream` - A stream containing the dummy-to-real ID mapping data.
    ///
    /// # Panics
    /// Panics if there is an error reading the stream or parsing the data.
    pub fn load_dummy_map(&mut self, dummy_map_stream: impl std::io::BufRead) {
        for line in dummy_map_stream.lines() {
            let line = line.expect("Failed to read line from dummy map stream");
            let tokens = line.split(',');
            let mut cnt = 0;
            let mut dummy_id: u32 = 0;
            let mut real_id: u32 = 0;

            for token in tokens {
                let id: u32 = token.parse().expect("Failed to parse ID");
                if cnt == 0 {
                    dummy_id = id;
                } else {
                    real_id = id;
                }
                cnt += 1;
            }

            // Populate the mappings
            self._dummy_pts.insert(dummy_id);
            self._has_dummy_pts.insert(real_id);
            self._dummy_to_real_map.insert(dummy_id, real_id);

            // Initialize the vector if the real_id is not already in the map
            self._real_to_dummy_map
                .entry(real_id)
                .or_default()
                .push(dummy_id);
        }

        println!("Loaded dummy map");
    }

    // First overload of cached_beam_search
    pub fn cached_beam_search_1(
        &mut self,
        query1: &[T],
        k_search: u64,
        l_search: u64,
        indices: &mut [u64],
        distances: Option<&mut [f32]>,
        beam_width: u64,
        use_reorder_data: bool,
        stats: Option<&mut QueryStats>,
    ) {
        self.cached_beam_search_4(
            query1,
            k_search,
            l_search,
            indices,
            distances,
            beam_width,
            false,
            LabelT::default(),
            u32::MAX,
            use_reorder_data,
            stats,
        );
    }

    // Second overload of cached_beam_search
    pub fn cached_beam_search_2(
        &mut self,
        query1: &[T],
        k_search: u64,
        l_search: u64,
        indices: &mut [u64],
        distances: Option<&mut [f32]>,
        beam_width: u64,
        use_filter: bool,
        filter_label: LabelT,
        use_reorder_data: bool,
        stats: Option<&mut QueryStats>,
    ) {
        self.cached_beam_search_4(
            query1,
            k_search,
            l_search,
            indices,
            distances,
            beam_width,
            use_filter,
            filter_label,
            u32::MAX,
            use_reorder_data,
            stats,
        );
    }

    // Third overload of cached_beam_search
    pub fn cached_beam_search_3(
        &mut self,
        query1: &[T],
        k_search: u64,
        l_search: u64,
        indices: &mut [u64],
        distances: Option<&mut [f32]>,
        beam_width: u64,
        io_limit: u32,
        use_reorder_data: bool,
        stats: Option<&mut QueryStats>,
    ) {
        let dummy_filter = LabelT::default();
        self.cached_beam_search_4(
            query1,
            k_search,
            l_search,
            indices,
            distances,
            beam_width,
            false,
            dummy_filter,
            io_limit,
            use_reorder_data,
            stats,
        );
    }

    // Fourth overload of cached_beam_search (main implementation)
    pub fn cached_beam_search_4(
        &mut self,
        query1: &[T],
        k_search: u64,
        l_search: u64,
        indices: &mut [u64],
        distances: Option<&mut [f32]>,
        beam_width: u64,
        use_filter: bool,
        filter_label: LabelT,
        io_limit: u32,
        use_reorder_data: bool,
        stats: Option<&mut QueryStats>,
    ) -> ANNResult<()> {
        let num_sector_per_nodes = div_round_up(self._max_node_len, SECTOR_LEN as u64);
        if beam_width > num_sector_per_nodes * MAX_N_SECTOR_READS as u64 {
            panic!("Beamwidth can not be higher than defaults::MAX_N_SECTOR_READS");
        }

        let mut manager =
            ScratchStoreManager::new(self._thread_data.clone(), Duration::from_secs(1))?;
        let data = manager.scratch_space().unwrap();
        let ctx = &mut data.io_context;
        let query_scratch = &mut data.scratch;
        // reset query scratch
        //query_scratch.reset();

        // copy query to thread specific aligned and allocated memory
        let mut query_norm: f32 = 0.0;

        // normalization step
        if self.metric == Metric::InnerProduct || self.metric == Metric::Cosine {
            let inherent_dim = if self.metric == Metric::Cosine {
                self._data_dim
            } else {
                self._data_dim - 1
            };

            let aligned_query_t = as_mut_slice(data.scratch.aligned_query_t().as_slice());
            for i in 0..inherent_dim as usize {
                aligned_query_t[i] = query1[i];
                query_norm += query1[i].into() * query1[i].into();
            }

            if self.metric == Metric::InnerProduct {
                aligned_query_t[self._data_dim as usize - 1] = T::default();
            }

            query_norm = query_norm.sqrt();

            for i in 0..inherent_dim as usize {
                aligned_query_t[i] = T::from(aligned_query_t[i].into() / query_norm);
            }

            let pq_query_scratch = data.scratch.pq_scratch().as_ref().unwrap();
            pq_query_scratch.initialize(self._data_dim as usize, aligned_query_t, 1.0);
        } else {
            let aligned_query_t = as_mut_slice(data.scratch.aligned_query_t().as_slice());
            for i in 0..self._data_dim as usize {
                aligned_query_t[i] = query1[i];
            }

            let pq_query_scratch = data.scratch.pq_scratch().as_ref().unwrap();
            pq_query_scratch.initialize(self._data_dim as usize, aligned_query_t, 1.0);
        }

        // pointers to buffers for data
        let data_buf = &data.scratch.coord_scratch;
        unsafe { _mm_prefetch(data_buf.as_ptr() as *const i8, _MM_HINT_T1) };

        // sector scratch
        let sector_scratch = &data.scratch.sector_scratch;
        let num_sectors_per_node = if self._nnodes_per_sector > 0 {
            1
        } else {
            div_round_up(self._max_node_len, SECTOR_LEN as u64)
        };

        // query <-> PQ chunk centers distances
        let query_rotated = as_mut_slice(
            data.scratch
                .pq_scratch()
                .as_ref()
                .unwrap()
                .rotated_query
                .as_slice(),
        );
        self._pq_table.preprocess_query(as_mut_slice(query_rotated));
        as_mut_slice(
            data.scratch
                .pq_scratch()
                .as_ref()
                .unwrap()
                .aligned_pqtable_dist_scratch
                .as_slice(),
        )
        .copy_from_slice(
            self._pq_table
                .populate_chunk_distances(query_rotated)
                .as_slice(),
        );

        // query <-> neighbor list
        //let dist_scratch = as_mut_slice(pq_query_scratch.aligned_dist_scratch.as_slice());
        // lambda to batch compute query<-> node distances in PQ space
        let mut query_timer = Instant::now();
        let mut io_timer = Instant::now();
        let mut cpu_timer = Instant::now();

        let mut best_medoid = 0;
        let mut best_dist = f32::MAX;

        if !use_filter {
            let query_float = as_mut_slice(
                data.scratch
                    .pq_scratch()
                    .as_ref()
                    .unwrap()
                    .aligned_query_float
                    .as_slice(),
            );
            for cur_m in 0..self._num_medoids {
                let a: VertexAny<'_, f32> = VertexAny::<f32>::new(query_float, 1);
                let b: VertexAny<'_, f32> = VertexAny::<f32>::new(
                    &self._centroid_data[self._aligned_dim as usize * cur_m..],
                    2,
                );
                let cur_expanded_dist = self.compare::<f32>(
                    query_float,
                    &self._centroid_data[self._aligned_dim as usize * cur_m..],
                );

                if cur_expanded_dist < best_dist {
                    best_medoid = self._medoids[cur_m];
                    best_dist = cur_expanded_dist;
                }
            }
        } else {
            if let Some(medoid_ids) = self._filter_to_medoid_ids.get(&filter_label) {
                let dist_scratch = as_mut_slice(
                    data.scratch
                        .pq_scratch()
                        .as_ref()
                        .unwrap()
                        .aligned_dist_scratch
                        .as_slice(),
                );
                let mut compute_dists = |ids: &[u32], n_ids: u64, dists_out: &mut [f32]| {
                    let out1 = aggregate_coords(ids, &self.data, self._n_chunks as usize);
                    as_mut_slice(
                        data.scratch
                            .pq_scratch()
                            .as_ref()
                            .unwrap()
                            .aligned_pq_coord_scratch
                            .as_slice(),
                    )
                    .copy_from_slice(out1.as_slice());
                    let out2 = pq_dist_lookup(
                        data.scratch
                            .pq_scratch()
                            .as_ref()
                            .unwrap()
                            .aligned_pq_coord_scratch
                            .as_slice(),
                        n_ids as usize,
                        self._n_chunks as usize,
                        data.scratch
                            .pq_scratch()
                            .as_ref()
                            .unwrap()
                            .aligned_pqtable_dist_scratch
                            .as_slice(),
                    );
                    dists_out.copy_from_slice(out2.as_slice());
                };

                for cur_m in 0..medoid_ids.len() {
                    compute_dists(&medoid_ids[cur_m..cur_m + 1], 1, dist_scratch);
                    let cur_expanded_dist = dist_scratch[0];
                    if cur_expanded_dist < best_dist {
                        best_medoid = medoid_ids[cur_m];
                        best_dist = cur_expanded_dist;
                    }
                }
            } else {
                panic!("Cannot find medoid for specified filter.");
            }
        }

        {
            let dist_scratch = as_mut_slice(
                data.scratch
                    .pq_scratch()
                    .as_ref()
                    .unwrap()
                    .aligned_dist_scratch
                    .as_slice(),
            );

            let mut compute_dists = |ids: &[u32], n_ids: u64, dists_out: &mut [f32]| {
                let out1 = aggregate_coords(ids, &self.data, self._n_chunks as usize);
                as_mut_slice(
                    data.scratch
                        .pq_scratch()
                        .as_ref()
                        .unwrap()
                        .aligned_pq_coord_scratch
                        .as_slice(),
                )
                .copy_from_slice(out1.as_slice());
                let out2 = pq_dist_lookup(
                    data.scratch
                        .pq_scratch()
                        .as_ref()
                        .unwrap()
                        .aligned_pq_coord_scratch
                        .as_slice(),
                    n_ids as usize,
                    self._n_chunks as usize,
                    data.scratch
                        .pq_scratch()
                        .as_ref()
                        .unwrap()
                        .aligned_pqtable_dist_scratch
                        .as_slice(),
                );
                dists_out.copy_from_slice(out2.as_slice());
            };

            compute_dists(&[best_medoid], 1, dist_scratch);

            data.scratch
                .best_candidates
                .insert(Neighbor::new(best_medoid, dist_scratch[0]));
            data.scratch.visited.insert(best_medoid as usize);
        }

        let mut cmps = 0;
        let mut hops = 0;
        let mut num_ios = 0;

        // cleared every iteration
        let mut frontier = Vec::with_capacity(2 * beam_width as usize);
        let mut frontier_nhoods = Vec::with_capacity(2 * beam_width as usize);
        let mut frontier_read_reqs = Vec::with_capacity(2 * beam_width as usize);
        let mut cached_nhoods = Vec::with_capacity(2 * beam_width as usize);

        let mut dummy_stats = QueryStats::default();
        let stats = stats.unwrap_or(&mut dummy_stats);

        while data.scratch.best_candidates.has_unexpanded_node() && num_ios < io_limit {
            // clear iteration state
            frontier.clear();
            frontier_nhoods.clear();
            frontier_read_reqs.clear();
            cached_nhoods.clear();
            data.scratch.sector_idx = 0;

            // find new beam
            let mut num_seen = 0;
            while data.scratch.best_candidates.has_unexpanded_node()
                && frontier.len() < beam_width as usize
                && num_seen < beam_width
            {
                let nbr = data.scratch.best_candidates.closest_notvisited();
                num_seen += 1;
                if let Some(iter) = self._nhood_cache.get(&nbr.id) {
                    cached_nhoods.push((nbr.id, iter.clone()));
                    stats.n_cache_hits += 1;
                } else {
                    frontier.push(nbr.id);
                }

                if self._count_visited_nodes {
                    self._node_visit_counter[nbr.id as usize].1 += 1;
                }
            }

            // read nhoods of frontier ids
            if !frontier.is_empty() {
                stats.n_hops += 1;
                for i in 0..frontier.len() {
                    let id = frontier[i];
                    let fnhood = (
                        id,
                        &sector_scratch[num_sectors_per_node as usize
                            * data.scratch.sector_idx
                            * SECTOR_LEN..],
                    );
                    data.scratch.sector_idx += 1;
                    frontier_nhoods.push(fnhood);
                    frontier_read_reqs.push(AlignedRead::new(
                        self.get_node_sector(id as u64) * SECTOR_LEN as u64,
                        fnhood.1,
                    )?);

                    stats.n_4k += 1;
                    stats.n_ios += 1;
                    num_ios += 1;
                }

                io_timer = Instant::now();
                self.reader.read(&mut frontier_read_reqs, ctx.as_ref());
                stats.io_us += io_timer.elapsed().as_micros() as f32;
            }

            // process cached nhoods
            for cached_nhood in &cached_nhoods {
                let node_fp_coords_copy = &self._coord_cache[&cached_nhood.0];
                let cur_expanded_dist = if !self._use_disk_index_pq {
                    let aligned_query_t = data.scratch.aligned_query_t().as_slice();
                    self.compare(aligned_query_t, node_fp_coords_copy)
                } else {
                    let base_vec = node_fp_coords_copy.as_ptr() as *const u8;
                    let base_vec = unsafe {
                        from_raw_parts(base_vec, node_fp_coords_copy.len() * size_of::<T>())
                    };

                    if self.metric == Metric::InnerProduct {
                        self._disk_pq_table.inner_product(
                            data.scratch
                                .pq_scratch()
                                .as_ref()
                                .unwrap()
                                .aligned_query_float
                                .as_slice(),
                            base_vec,
                        )
                    } else {
                        self._disk_pq_table.l2_distance(
                            data.scratch
                                .pq_scratch()
                                .as_ref()
                                .unwrap()
                                .aligned_query_float
                                .as_slice(),
                            base_vec,
                        )
                    }
                };

                // let full_retset = &mut ;
                data.scratch
                    .full_return_set
                    .push(Neighbor::new(cached_nhood.0, cur_expanded_dist));

                let nnbrs = cached_nhood.1 .0;
                let node_nbrs = &cached_nhood.1 .1;

                // compute node_nbrs <-> query dists in PQ space
                cpu_timer = Instant::now();

                let mut compute_dists = |ids: &[u32], n_ids: u64, dists_out: &mut [f32]| {
                    let out1 = aggregate_coords(ids, &self.data, self._n_chunks as usize);
                    as_mut_slice(
                        data.scratch
                            .pq_scratch()
                            .as_ref()
                            .unwrap()
                            .aligned_pq_coord_scratch
                            .as_slice(),
                    )
                    .copy_from_slice(out1.as_slice());
                    let out2 = pq_dist_lookup(
                        data.scratch
                            .pq_scratch()
                            .as_ref()
                            .unwrap()
                            .aligned_pq_coord_scratch
                            .as_slice(),
                        n_ids as usize,
                        self._n_chunks as usize,
                        data.scratch
                            .pq_scratch()
                            .as_ref()
                            .unwrap()
                            .aligned_pqtable_dist_scratch
                            .as_slice(),
                    );
                    dists_out.copy_from_slice(out2.as_slice());
                };

                {
                    let dist_scratch = as_mut_slice(
                        data.scratch
                            .pq_scratch()
                            .as_ref()
                            .unwrap()
                            .aligned_dist_scratch
                            .as_slice(),
                    );

                    compute_dists(node_nbrs, nnbrs as u64, dist_scratch);
                    stats.n_cmps += nnbrs;
                    stats.cpu_us += cpu_timer.elapsed().as_micros() as f32;
                }

                // process prefetched nhood
                for m in 0..nnbrs as usize {
                    let id = node_nbrs[m];
                    if data.scratch.visited.insert(id as usize) {
                        if !use_filter && self._dummy_pts.contains(&id) {
                            continue;
                        }
                        if use_filter
                            && !self.point_has_label(id, filter_label)
                            && (!self._use_universal_label
                                || !self.point_has_label(id, self._universal_filter_label))
                        {
                            continue;
                        }
                        cmps += 1;

                        let dist_scratch = as_mut_slice(
                            data.scratch
                                .pq_scratch()
                                .as_ref()
                                .unwrap()
                                .aligned_dist_scratch
                                .as_slice(),
                        );
                        let dist = dist_scratch[m];
                        data.scratch.best_candidates.insert(Neighbor::new(id, dist));
                    }
                }
            }

            for frontier_nhood in &frontier_nhoods {
                let offset = if self._nnodes_per_sector == 0 {
                    0
                } else {
                    (frontier_nhood.0 as u64 % self._nnodes_per_sector) * self._max_node_len
                };

                let node_disk_buf = &frontier_nhood.1[offset as usize..];
                let node_buf = &node_disk_buf[self._disk_bytes_per_point as usize..];
                let nnbrs = unsafe { *(node_buf.as_ptr() as *const u64) };
                let node_fp_coords = node_disk_buf.as_ptr() as *const T;
                let data_buf = unsafe {
                    from_raw_parts(
                        node_fp_coords,
                        self._disk_bytes_per_point as usize / size_of::<T>(),
                    )
                };

                let data_buf = data_buf.to_vec();
                let cur_expanded_dist = if !self._use_disk_index_pq {
                    let aligned_query_t = data.scratch.aligned_query_t().as_slice();
                    self.compare(aligned_query_t, &data_buf)
                } else {
                    let tslice = unsafe {
                        from_raw_parts(
                            data_buf.as_ptr() as *const u8,
                            data_buf.len() * size_of::<T>(),
                        )
                    };

                    let query_float = as_mut_slice(
                        data.scratch
                            .pq_scratch()
                            .as_ref()
                            .unwrap()
                            .aligned_query_float
                            .as_slice(),
                    );
                    if self.metric == Metric::InnerProduct {
                        self._disk_pq_table.inner_product(query_float, &tslice)
                    } else {
                        self._disk_pq_table.l2_distance(query_float, &tslice)
                    }
                };
                data.scratch
                    .full_return_set
                    .push(Neighbor::new(frontier_nhood.0, cur_expanded_dist));
                let node_nbrs = unsafe {
                    from_raw_parts((node_buf.as_ptr() as *const u32).add(1), nnbrs as usize)
                };

                // compute node_nbrs <-> query dist in PQ space
                cpu_timer = Instant::now();

                let mut compute_dists = |ids: &[u32], n_ids: u64, dists_out: &mut [f32]| {
                    let out1 = aggregate_coords(ids, &self.data, self._n_chunks as usize);
                    as_mut_slice(
                        data.scratch
                            .pq_scratch()
                            .as_ref()
                            .unwrap()
                            .aligned_pq_coord_scratch
                            .as_slice(),
                    )
                    .copy_from_slice(out1.as_slice());
                    let out2 = pq_dist_lookup(
                        data.scratch
                            .pq_scratch()
                            .as_ref()
                            .unwrap()
                            .aligned_pq_coord_scratch
                            .as_slice(),
                        n_ids as usize,
                        self._n_chunks as usize,
                        data.scratch
                            .pq_scratch()
                            .as_ref()
                            .unwrap()
                            .aligned_pqtable_dist_scratch
                            .as_slice(),
                    );
                    dists_out.copy_from_slice(out2.as_slice());
                };

                {
                    let dist_scratch = as_mut_slice(
                        data.scratch
                            .pq_scratch()
                            .as_ref()
                            .unwrap()
                            .aligned_dist_scratch
                            .as_slice(),
                    );

                    compute_dists(node_nbrs, nnbrs, dist_scratch);
                }
                stats.n_cmps += nnbrs as u32;
                stats.cpu_us += cpu_timer.elapsed().as_micros() as f32;

                cpu_timer = Instant::now();
                // process prefetch-ed nhood
                for m in 0..nnbrs as usize {
                    let id = node_nbrs[m];
                    if data.scratch.visited.insert(id as usize) {
                        if !use_filter && self._dummy_pts.contains(&id) {
                            continue;
                        }
                        if use_filter
                            && !self.point_has_label(id, filter_label)
                            && (!self._use_universal_label
                                || !self.point_has_label(id, self._universal_filter_label))
                        {
                            continue;
                        }
                        cmps += 1;
                        let dist_scratch = as_mut_slice(
                            data.scratch
                                .pq_scratch()
                                .as_ref()
                                .unwrap()
                                .aligned_dist_scratch
                                .as_slice(),
                        );
                        let dist = dist_scratch[m];
                        stats.n_cmps += 1;
                        data.scratch.best_candidates.insert(Neighbor::new(id, dist));
                    }
                }

                stats.cpu_us += cpu_timer.elapsed().as_micros() as f32;
            }

            hops += 1;
        }

        // re-sort by distance
        data.scratch
            .full_return_set
            .sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());

        if use_reorder_data {
            if !self._reorder_data_exists {
                panic!("Requested use of reordering data which does not exist in index file");
            }

            let mut vec_read_reqs = Vec::new();

            if data.scratch.full_return_set.len()
                > (k_search * FULL_PRECISION_REORDER_MULTIPLIER) as usize
            {
                data.scratch
                    .full_return_set
                    .truncate((k_search * FULL_PRECISION_REORDER_MULTIPLIER) as usize);
            }

            for i in 0..data.scratch.full_return_set.len() {
                let offset = (data.scratch.full_return_set[i].id as u64 / self._nvecs_per_sector
                    + self._reorder_data_start_sector)
                    * SECTOR_LEN as u64;

                vec_read_reqs.push(AlignedRead::new(
                    offset,
                    &sector_scratch[i * SECTOR_LEN..i * SECTOR_LEN + SECTOR_LEN],
                )?);

                stats.n_4k += 1;
                stats.n_ios += 1;
            }

            io_timer = Instant::now();
            self.reader.read(&mut vec_read_reqs, ctx.as_ref());
            stats.io_us += io_timer.elapsed().as_micros() as f32;

            let full_retset_len = data.scratch.full_return_set.len();
            for i in 0..full_retset_len {
                let id = data.scratch.full_return_set[i].id as u64;
                let offset =
                    (id as u64 % self._nvecs_per_sector) * self._data_dim * size_of::<f32>() as u64;
                let location = &sector_scratch[i * SECTOR_LEN + offset as usize..];
                let tlocation = location.as_ptr() as *mut T;
                let tlocation = unsafe { from_raw_parts(tlocation, self._data_dim as usize) };

                data.scratch.full_return_set[i].distance =
                    self.compare(data.scratch.aligned_query_t().as_slice(), tlocation);
            }

            data.scratch
                .full_return_set
                .sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        }

        let has_distance;
        let mut dummy_dist = vec![];
        let distances = if let Some(distances) = distances {
            has_distance = true;
            distances
        } else {
            has_distance = false;
            &mut dummy_dist[0..]
        };

        // copy k_search values
        for i in 0..k_search as usize {
            indices[i] = data.scratch.full_return_set[i].id as u64;
            let key = data.scratch.full_return_set[i].id;
            if self._dummy_pts.contains(&key) {
                indices[i] = self._dummy_to_real_map[&key] as u64;
            }

            if has_distance {
                distances[i] = data.scratch.full_return_set[i].distance;
                if self.metric == Metric::InnerProduct {
                    // flip the sign to convert min to max
                    distances[i] = -distances[i];
                    // rescale to revert back to original norms
                    if self._max_base_norm != 0.0 {
                        distances[i] *= self._max_base_norm * query_norm;
                    }
                }
            }
        }

        stats.total_us = query_timer.elapsed().as_micros() as f32;

        Ok(())
    }

    // Range search implementation
    pub fn range_search(
        &mut self,
        query1: &[T],
        range: f64,
        min_l_search: u64,
        max_l_search: u64,
        indices: &mut Vec<u64>,
        distances: &mut Vec<f32>,
        min_beam_width: u64,
        stats: Option<&mut QueryStats>,
    ) -> u32 {
        let mut res_count = 0;
        let mut stop_flag = false;
        let mut l_search = min_l_search as u32;

        let stats2 = stats.unwrap();

        while !stop_flag {
            indices.resize(l_search as usize, 0);
            distances.resize(l_search as usize, f32::MAX);

            let mut cur_bw = if min_beam_width > (l_search as u64 / 5) {
                min_beam_width
            } else {
                l_search as u64 / 5
            };
            cur_bw = if cur_bw > 100 { 100 } else { cur_bw };

            self.cached_beam_search_1(
                query1,
                l_search as u64,
                l_search as u64,
                indices,
                Some(distances),
                cur_bw,
                false,
                Some(stats2),
            );

            for i in 0..l_search {
                if distances[i as usize] > range as f32 {
                    res_count = i;
                    break;
                } else if i == l_search - 1 {
                    res_count = l_search;
                }
            }

            if res_count < (l_search / 2) {
                stop_flag = true;
            }

            l_search *= 2;
            if l_search > max_l_search as u32 {
                stop_flag = true;
            }
        }

        indices.resize(res_count as usize, 0);
        distances.resize(res_count as usize, 0.0);
        res_count
    }

    pub fn get_data_dim(&self) -> u64 {
        self._data_dim as u64
    }

    pub fn get_metric(&self) -> Metric {
        self.metric
    }

    pub fn get_pq_vector(&self, vid: u64) -> Vec<u8> {
        let start = (vid * self._n_chunks) as usize;
        let end = start + self._n_chunks as usize;
        self.data[start..end].to_vec()
    }

    pub fn get_num_points(&self) -> u64 {
        self._num_points
    }
}
