/*
 * Licensed under the MIT license.
 */
#![allow(dead_code)] // Todo: Remove this when the disk index query code is complete.
use std::mem;
use std::vec::Vec;

use hashbrown::HashSet;

use crate::{
    common::{ANNResult, AlignedBoxWithSlice},
    model::{
        data_store::{DiskScratchDatasetAny, MAX_N},
        Neighbor, NeighborPriorityQueue,
    },
};

use super::{PQScratch, Scratch, MAX_GRAPH_DEGREE, QUERY_ALIGNMENT_OF_T_SIZE};

// Scratch space for disk index based search.
pub struct SSDQueryScratchAny<T: Default + Copy> {
    // Disk scratch dataset storing fp vectors with aligned dim (N)
    pub scratch_dataset: DiskScratchDatasetAny<T>,

    // The query scratch.
    pub query: AlignedBoxWithSlice<T>,

    /// The PQ Scratch.
    pub pq_scratch: Option<Box<PQScratch>>,

    // The visited set.
    pub id_scratch: HashSet<u32>,

    /// Best candidates, whose size is candidate_queue_size
    pub best_candidates: NeighborPriorityQueue,

    // Full return set.
    pub full_return_set: Vec<Neighbor>,

    pub coord_scratch: Vec<T>, // MUST BE AT LEAST [sizeof(T) * data_dim]

    pub sector_scratch: Vec<u8>, // MUST BE AT LEAST [MAX_N_SECTOR_READS * SECTOR_LEN]

    pub sector_idx: usize,

    // may duplicate with id_scratch
    pub visited: HashSet<usize>,
    // TODO: what is retset for? may duplicate with best_candidates
    //retset: NeighborPriorityQueue,
}

//
impl<T: Copy + Default> SSDQueryScratchAny<T> {
    pub fn new(
        visited_reserve: usize,
        candidate_queue_size: usize,
        init_pq_scratch: bool,
    ) -> ANNResult<Self> {
        let scratch_dataset = DiskScratchDatasetAny::<T>::new()?;

        let query =
            AlignedBoxWithSlice::<T>::new(MAX_N, mem::size_of::<T>() * QUERY_ALIGNMENT_OF_T_SIZE)?;

        let id_scratch = HashSet::<u32>::with_capacity(visited_reserve);
        let full_return_set = Vec::<Neighbor>::with_capacity(visited_reserve);
        let best_candidates = NeighborPriorityQueue::with_capacity(candidate_queue_size);

        let pq_scratch = if init_pq_scratch {
            Some(Box::new(PQScratch::new(MAX_GRAPH_DEGREE, MAX_N)?))
        } else {
            None
        };

        Ok(Self {
            scratch_dataset,
            query,
            pq_scratch,
            id_scratch,
            best_candidates,
            full_return_set,
            coord_scratch: Vec::new(),
            sector_scratch: Vec::new(),
            sector_idx: 0usize,
            visited: HashSet::new(),
        })
    }

    pub fn pq_scratch(&self) -> &Option<Box<PQScratch>> {
        &self.pq_scratch
    }

    pub fn aligned_query_t(&self) -> &AlignedBoxWithSlice<T> {
        return &self.query;
    }

    pub fn reset(&mut self) {
        // self.scratch_dataset.();
        // self.query();
        self.pq_scratch = None;
        self.id_scratch.clear();
        self.best_candidates.clear();
        self.full_return_set.clear();
    }
}

impl<T: Default + Copy> Scratch for SSDQueryScratchAny<T> {
    fn clear(&mut self) {
        self.id_scratch.clear();
        self.best_candidates.clear();
        self.full_return_set.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new() {
        // Arrange
        let visited_reserve = 100;
        let candidate_queue_size = 10;
        let init_pq_scratch = true;

        // Act
        let result =
            SSDQueryScratchAny::<u32>::new(visited_reserve, candidate_queue_size, init_pq_scratch);

        // Assert
        assert!(result.is_ok());

        let scratch = result.unwrap();

        // Assert the properties of the scratch instance
        assert!(scratch.pq_scratch.is_some());
        assert!(scratch.id_scratch.is_empty());
        assert!(scratch.best_candidates.size() == 0);
        assert!(scratch.full_return_set.is_empty());
    }

    #[test]
    fn test_clear() {
        // Arrange
        let mut scratch = SSDQueryScratchAny::<u32>::new(100, 10, true).unwrap();

        // Add some data to scratch fields
        scratch.id_scratch.insert(1);
        scratch.best_candidates.insert(Neighbor::new(2, 0.5));
        scratch.full_return_set.push(Neighbor::new(3, 0.8));

        // Act
        scratch.clear();

        // Assert
        assert!(scratch.id_scratch.is_empty());
        assert!(scratch.best_candidates.size() == 0);
        assert!(scratch.full_return_set.is_empty());
    }
}
