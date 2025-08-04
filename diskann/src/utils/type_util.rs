use std::any::{Any, TypeId};
pub fn is_f32<T: Any>() -> bool {
    TypeId::of::<T>() == TypeId::of::<f32>()
}

pub fn is_f64<T: Any>() -> bool {
    TypeId::of::<T>() == TypeId::of::<f64>()
}

pub fn is_floating_point<T: Any>() -> bool {
    is_f32::<T>() || is_f64::<T>()
}
