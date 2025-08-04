/*
 * Licensed under the MIT license.
 */
#![warn(missing_debug_implementations, missing_docs)]

//! VertexAny

use std::array::TryFromSliceError;

use vector::{FullPrecisionDistanceAny, Metric};

/// Vertex with data type T and dimension N
#[derive(Debug)]
pub struct VertexAny<'a, T>
where
    [T]: FullPrecisionDistanceAny<T>,
{
    /// Vertex value
    val: &'a [T],

    /// Vertex Id
    id: u32,
}

impl<'a, T> VertexAny<'a, T>
where
    [T]: FullPrecisionDistanceAny<T>,
{
    /// Create the vertex with data
    pub fn new(val: &'a [T], id: u32) -> Self {
        Self { val, id }
    }

    /// Compare the vertex with another.
    #[inline(always)]
    pub fn compare(&self, other: &VertexAny<'a, T>, metric: Metric) -> f32 {
        <[T]>::distance_compare(self.val, other.val, metric)
    }

    /// Get the vector associated with the vertex.
    #[inline]
    pub fn vector(&self) -> &[T] {
        self.val
    }

    /// Get the vertex id.
    #[inline]
    pub fn vertex_id(&self) -> u32 {
        self.id
    }
}

impl<'a, T> TryFrom<(&'a [T], u32)> for VertexAny<'a, T>
where
    [T]: FullPrecisionDistanceAny<T>,
{
    type Error = TryFromSliceError;

    fn try_from((mem_slice, id): (&'a [T], u32)) -> Result<Self, Self::Error> {
        let array: &[T] = mem_slice.try_into()?;
        Ok(VertexAny::new(array, id))
    }
}
