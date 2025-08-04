use std::sync::Arc;

use crate::{
    common::ANNResult,
    model::{AlignedRead, IOContext},
};

pub trait AlignedFileReader: Send + Sync {
    // Returns the thread-specific context
    // Returns (io_context_t)(-1) if thread is not registered
    fn get_ctx(&self) -> ANNResult<Arc<IOContext>>;

    // Register thread-id for a context
    fn register_thread(&self) -> ANNResult<()>;
    // De-register thread-id for a context
    fn deregister_thread(&mut self);
    // De-register all threads
    fn deregister_all_threads(&mut self);

    // Open file (blocking call)
    fn open(&mut self, fname: &str);
    // Close file (blocking call)
    fn close(&mut self);

    // Process batch of aligned requests in parallel (blocking call)
    fn read<T>(
        &mut self,
        read_reqs: &mut [AlignedRead<T>],
        ctx: Option<&Arc<IOContext>>,
    ) -> ANNResult<()>;
}
