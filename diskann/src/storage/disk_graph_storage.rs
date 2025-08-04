/*
 * Copyright (c) Microsoft Corporation. All rights reserved.
 * Licensed under the MIT license.
 */
#![warn(missing_docs)]

//! Disk graph storage

use std::sync::{Arc, Mutex};

use crate::{
    common::{ANNError, ANNResult},
    disk_search::AlignedFileReader,
    model::{AlignedRead, IOContext, WindowsAlignedFileReader},
};

/// Graph storage for disk index
/// One thread has one storage instance
pub struct DiskGraphStorage {
    /// Disk graph reader
    disk_graph_reader: Arc<Mutex<WindowsAlignedFileReader>>,

    /// IOContext of current thread
    ctx: Arc<IOContext>,
}

impl DiskGraphStorage {
    /// Create a new DiskGraphStorage instance
    pub fn new(disk_graph_reader: Arc<Mutex<WindowsAlignedFileReader>>) -> ANNResult<Self> {
        let ctx = disk_graph_reader
            .lock()
            .map_err(|_err| ANNError::Other {
                err: "()".to_owned(),
            })?
            .get_ctx()?;
        Ok(Self {
            disk_graph_reader: disk_graph_reader.clone(),
            ctx,
        })
    }

    /// Read disk graph data
    pub fn read<T>(&self, read_requests: &mut [AlignedRead<T>]) -> ANNResult<()> {
        let mut reader = self.disk_graph_reader.lock().unwrap();
        reader.read(read_requests, Some(&self.ctx))
    }
}
