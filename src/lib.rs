use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::{Hash, Hasher};

use metrohash::MetroHash64;
use rand::Rng;

/// Hashes a string key using MetroHash64 with seed 0, matching the
/// doublejump-node C++ implementation.
pub fn hash_key(key: &str) -> u64 {
    let mut hasher = MetroHash64::new();
    hasher.write(key.as_bytes());
    hasher.finish()
}

/// Implements Google's Jump Consistent Hash algorithm.
/// `num_buckets` must be positive.
fn google_jump_hash(mut key: u64, num_buckets: i32) -> i32 {
    if num_buckets < 1 {
        panic!("num_buckets must be a positive integer, got {}", num_buckets);
    }

    let mut b: i64 = -1;
    let mut j: i64 = 0;

    while j < num_buckets as i64 {
        b = j;
        key = key.wrapping_mul(2862933555777941757).wrapping_add(1);

        let dividend = (1i64 << 31) as f64;
        let divisor = ((key >> 33) + 1) as f64;
        let jump_ratio = dividend / divisor;
        j = ((b + 1) as f64 * jump_ratio) as i64;

        if j < 0 {
            j = num_buckets as i64;
        }
    }
    b as i32
}

/// A multiplier used in the `CompactHolder`'s get method to derive a different
/// hash stream for the same key, reducing correlation with the `LooseHolder`'s hashing.
const COMPACT_HASH_MULTIPLIER: u64 = 0xc6a4a7935bd1e995;

/// Internal structure for the "loose" part of the DoubleJumpHash.
///
/// Matches the C++ LooseHolder behavior including lazy sorting via `ensureSorted()`.
#[derive(Debug)]
struct LooseHolder<T: Eq + Hash + Clone + Ord> {
    a: Vec<Option<T>>,
    m: HashMap<T, usize>,
    f: Vec<usize>,
    sorted: bool,
}

impl<T: Eq + Hash + Clone + Ord> LooseHolder<T> {
    fn new() -> Self {
        LooseHolder {
            a: Vec::new(),
            m: HashMap::new(),
            f: Vec::new(),
            sorted: true,
        }
    }

    fn add(&mut self, obj: T) {
        if self.m.contains_key(&obj) {
            return;
        }
        if let Some(idx) = self.f.pop() {
            self.a[idx] = Some(obj.clone());
            self.m.insert(obj, idx);
        } else {
            self.a.push(Some(obj.clone()));
            self.m.insert(obj, self.a.len() - 1);
        }
        self.sorted = false;
    }

    fn remove(&mut self, obj: &T) {
        if let Some(idx) = self.m.remove(obj) {
            self.a[idx] = None;
            self.f.push(idx);
        }
    }

    /// Sorts the arena lazily before lookup, matching C++ `ensureSorted()`.
    /// After sorting, rebuilds the map and free list to reflect new positions.
    fn ensure_sorted(&mut self) {
        if self.sorted {
            return;
        }
        self.a.sort();
        self.m.clear();
        self.f.clear();
        for (i, slot) in self.a.iter().enumerate() {
            match slot {
                Some(item) => {
                    self.m.insert(item.clone(), i);
                }
                None => {
                    self.f.push(i);
                }
            }
        }
        self.sorted = true;
    }

    fn get(&mut self, key: u64) -> Option<T> {
        if self.a.is_empty() {
            return None;
        }
        self.ensure_sorted();
        let num_buckets = self.a.len() as i32;
        let hash_idx = google_jump_hash(key, num_buckets) as usize;
        self.a[hash_idx].as_ref().cloned()
    }

    fn shrink(&mut self) {
        if self.f.is_empty() {
            return;
        }

        let mut new_a: Vec<Option<T>> = Vec::with_capacity(self.m.len());
        let mut new_m: HashMap<T, usize> = HashMap::with_capacity(self.m.len());

        for opt_item_t in std::mem::take(&mut self.a) {
            if let Some(item_t) = opt_item_t {
                let new_idx = new_a.len();
                new_a.push(Some(item_t.clone()));
                new_m.insert(item_t, new_idx);
            }
        }

        self.a = new_a;
        self.m = new_m;
        self.f.clear();
        self.sorted = true;
    }

    /// Returns a vec of all non-None items in arena order.
    fn get_array(&self) -> Vec<T> {
        self.a.iter().filter_map(|opt| opt.clone()).collect()
    }
}

/// Internal structure for the "compact" part of the DoubleJumpHash.
///
/// Matches the C++ CompactHolder behavior including lazy sorting.
#[derive(Debug)]
struct CompactHolder<T: Eq + Hash + Clone + Ord> {
    a: Vec<T>,
    m: HashMap<T, usize>,
    sorted: bool,
}

impl<T: Eq + Hash + Clone + Ord> CompactHolder<T> {
    fn new() -> Self {
        CompactHolder {
            a: Vec::new(),
            m: HashMap::new(),
            sorted: true,
        }
    }

    fn add(&mut self, obj: T) {
        if self.m.contains_key(&obj) {
            return;
        }
        self.a.push(obj.clone());
        self.m.insert(obj, self.a.len() - 1);
        self.sorted = false;
    }

    fn remove(&mut self, obj: &T) {
        if let Some(&idx) = self.m.get(obj) {
            self.m.remove(obj);
            let _swapped_out_obj = self.a.swap_remove(idx);
            if idx < self.a.len() {
                let moved_element = &self.a[idx];
                self.m.insert(moved_element.clone(), idx);
            }
            self.sorted = false;
        }
    }

    /// Sorts the array lazily before lookup, rebuilding the map.
    fn ensure_sorted(&mut self) {
        if self.sorted {
            return;
        }
        self.a.sort();
        self.m.clear();
        for (i, item) in self.a.iter().enumerate() {
            self.m.insert(item.clone(), i);
        }
        self.sorted = true;
    }

    fn get(&mut self, key: u64) -> Option<T> {
        if self.a.is_empty() {
            return None;
        }
        self.ensure_sorted();
        let num_buckets = self.a.len() as i32;
        let h_key = key.wrapping_mul(COMPACT_HASH_MULTIPLIER);
        let hash_idx = google_jump_hash(h_key, num_buckets) as usize;
        self.a.get(hash_idx).cloned()
    }

    /// Replaces the compact array and map with a new array, matching C++
    /// `CompactHolder::shrink(const vector<string>&)`.
    fn shrink(&mut self, new_a: Vec<T>) {
        self.m.clear();
        for (i, item) in new_a.iter().enumerate() {
            self.m.insert(item.clone(), i);
        }
        self.a = new_a;
        self.sorted = true;
    }
}

/// A Double Jump consistent hash data structure.
///
/// `DoubleJumpHash` allows for efficient distribution of keys among a
/// dynamically changing set of items `T`. It supports adding and removing
/// items while minimizing key remapping, using an underlying Google's
/// Jump Consistent Hash algorithm.
///
/// Type `T` must implement `Eq`, `Hash`, `Clone`, `Debug`, and `Ord`.
#[derive(Debug)]
pub struct DoubleJumpHash<T: Eq + Hash + Clone + Ord> {
    loose: LooseHolder<T>,
    compact: CompactHolder<T>,
}

impl<T: Eq + Hash + Clone + Debug + Ord> DoubleJumpHash<T> {
    /// Creates a new, empty `DoubleJumpHash`.
    pub fn new() -> Self {
        DoubleJumpHash {
            loose: LooseHolder::new(),
            compact: CompactHolder::new(),
        }
    }

    /// Adds an object to the hash.
    ///
    /// The object is added to both the loose and compact internal holders.
    /// If the object already exists, this operation has no effect.
    pub fn add(&mut self, obj: T) {
        self.loose.add(obj.clone());
        self.compact.add(obj);
    }

    /// Removes an object from the hash.
    ///
    /// The object is removed from both the loose and compact internal holders.
    /// If the object does not exist, this operation has no effect.
    pub fn remove(&mut self, obj: &T) {
        self.loose.remove(obj);
        self.compact.remove(obj);
    }

    /// Returns the number of objects currently in the hash.
    pub fn len(&self) -> usize {
        self.compact.a.len()
    }

    /// Returns true if the hash contains no objects.
    pub fn is_empty(&self) -> bool {
        self.compact.a.is_empty()
    }

    /// Returns the current capacity of the internal loose object holder's arena.
    pub fn loose_len(&self) -> usize {
        self.loose.a.len()
    }

    /// Shrinks the internal holders by removing all free slots.
    ///
    /// After loose shrinks, syncs the compact holder with loose's array,
    /// matching the C++ behavior.
    pub fn shrink(&mut self) {
        self.loose.shrink();
        let new_a = self.loose.get_array();
        self.compact.shrink(new_a);
    }

    /// Retrieves an object from the hash based on a 64-bit key.
    ///
    /// Uses `&mut self` because lookup triggers lazy sorting internally.
    pub fn get_by_hash(&mut self, key: u64) -> Option<T> {
        if self.loose.a.is_empty() {
            return self.compact.get(key);
        }

        if let Some(obj) = self.loose.get(key) {
            Some(obj)
        } else {
            self.compact.get(key)
        }
    }

    /// Returns a vector containing clones of all objects currently in the hash.
    pub fn all(&self) -> Vec<T> {
        self.compact.a.clone()
    }

    /// Returns a randomly selected object from the hash.
    pub fn random(&self) -> Option<T> {
        if self.compact.a.is_empty() {
            None
        } else {
            let mut rng = rand::rng();
            let idx = rng.random_range(0..self.compact.a.len());
            self.compact.a.get(idx).cloned()
        }
    }
}

/// String-specific methods for Node.js compatibility.
/// The doublejump-node C++ addon only works with strings and uses MetroHash64.
impl DoubleJumpHash<String> {
    /// Retrieves an object from the hash based on a string key.
    ///
    /// Hashes the key using MetroHash64 (matching doublejump-node) and looks
    /// up the result.
    pub fn get(&mut self, key: &str) -> Option<String> {
        let hash = hash_key(key);
        self.get_by_hash(hash)
    }
}

impl<T: Eq + Hash + Clone + Debug + Ord> Default for DoubleJumpHash<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn invariant_check<T: Eq + Hash + Clone + Debug + Ord>(h: &DoubleJumpHash<T>) {
        assert_eq!(
            h.loose.a.len(),
            h.loose.m.len() + h.loose.f.len(),
            "Loose holder: a.len != m.len + f.len"
        );
        assert_eq!(
            h.compact.a.len(),
            h.compact.m.len(),
            "Compact holder: a.len != m.len"
        );

        for (item, &idx) in &h.loose.m {
            assert!(idx < h.loose.a.len(), "Loose map index out of bounds");
            assert_eq!(
                h.loose.a[idx].as_ref(),
                Some(item),
                "Loose map item mismatch in 'a'"
            );
        }

        let mut free_slots_set = std::collections::HashSet::new();
        for &idx in &h.loose.f {
            assert!(idx < h.loose.a.len(), "Loose free list index out of bounds");
            assert!(h.loose.a[idx].is_none(), "Loose free list slot not None");
            assert!(free_slots_set.insert(idx), "Duplicate index in free list");
        }

        for (item, &idx) in &h.compact.m {
            assert!(idx < h.compact.a.len(), "Compact map index out of bounds");
            assert_eq!(
                &h.compact.a[idx], item,
                "Compact map item mismatch in 'a'"
            );
        }
        assert_eq!(h.all().len(), h.len(), "all().len() != len()");
    }

    #[test]
    fn test_hash_new() {
        let h: DoubleJumpHash<String> = DoubleJumpHash::new();
        assert_eq!(h.len(), 0);
        assert_eq!(h.loose_len(), 0);
        invariant_check(&h);
    }

    #[test]
    fn test_hash_add_basic() {
        let mut h = DoubleJumpHash::new();
        h.add(100);
        assert_eq!(h.len(), 1);
        assert_eq!(h.loose_len(), 1);
        invariant_check(&h);

        h.add(200);
        assert_eq!(h.len(), 2);
        assert_eq!(h.loose_len(), 2);
        invariant_check(&h);

        h.add(100);
        assert_eq!(h.len(), 2);
        invariant_check(&h);
    }

    #[test]
    fn test_hash_remove_basic() {
        let mut h = DoubleJumpHash::new();
        h.add(100);
        h.add(200);
        h.add(300);
        invariant_check(&h);

        h.remove(&200);
        assert_eq!(h.len(), 2);
        assert_eq!(h.loose_len(), 3);
        invariant_check(&h);
        let all_items = h.all();
        assert!(!all_items.contains(&200));

        h.remove(&100);
        assert_eq!(h.len(), 1);
        assert_eq!(h.loose_len(), 3);
        invariant_check(&h);

        h.remove(&300);
        assert_eq!(h.len(), 0);
        assert_eq!(h.loose_len(), 3);
        invariant_check(&h);
    }

    #[test]
    fn test_hash_get_basic() {
        let mut h = DoubleJumpHash::new();
        assert!(h.get_by_hash(123).is_none());

        let nodes: Vec<String> = (0..10).map(|i| format!("node{}", i)).collect();
        for node in nodes.iter() {
            h.add(node.clone());
        }
        invariant_check(&h);
        assert_eq!(h.len(), 10);

        for i in 0..30 {
            assert!(
                h.get_by_hash(i as u64).is_some(),
                "Expected Some for key {}",
                i
            );
        }

        h.remove(&"node5".to_string());
        h.remove(&"node0".to_string());
        invariant_check(&h);
        assert_eq!(h.len(), 8);

        for i in 0..30 {
            assert!(
                h.get_by_hash(i as u64).is_some(),
                "Expected Some for key {} after removals",
                i
            );
        }

        for node in nodes.iter() {
            h.remove(node);
        }
        invariant_check(&h);
        assert_eq!(h.len(), 0);
        assert!(
            h.get_by_hash(123).is_none(),
            "Expected None after all removed"
        );
    }

    #[test]
    fn test_hash_shrink() {
        let mut h = DoubleJumpHash::new();
        for i in 0..10 {
            h.add(i);
        }
        invariant_check(&h);

        for i in 0..5 {
            h.remove(&i);
        }
        assert_eq!(h.len(), 5);
        assert_eq!(h.loose_len(), 10);
        invariant_check(&h);

        h.shrink();
        assert_eq!(h.len(), 5);
        assert_eq!(h.loose_len(), 5);
        assert_eq!(h.loose.f.len(), 0);
        invariant_check(&h);
    }

    #[test]
    #[should_panic(expected = "num_buckets must be a positive integer, got 0")]
    fn google_jump_hash_zero_buckets() {
        google_jump_hash(123, 0);
    }

    #[test]
    #[should_panic(expected = "num_buckets must be a positive integer, got -5")]
    fn google_jump_hash_negative_buckets() {
        google_jump_hash(123, -5);
    }

    #[test]
    fn google_jump_hash_properties() {
        let num_buckets = 10;
        for k in 0..1000 {
            let bucket = google_jump_hash(k, num_buckets);
            assert!(bucket >= 0 && bucket < num_buckets);
        }

        assert_eq!(google_jump_hash(12345, 50), google_jump_hash(12345, 50));

        let key = 789;
        let b10 = google_jump_hash(key, 10);
        let b11 = google_jump_hash(key, 11);
        assert!(b11 == b10 || b11 == 10);
    }

    #[test]
    fn test_metrohash64_test_vector() {
        // The C++ MetroHash64 test vector for "test_string" with seed 0
        // Expected bytes: {0x6B, 0x75, 0x3D, 0xAE, 0x06, 0x70, 0x4B, 0xAD}
        // As a little-endian u64: 0xAD4B7006AE3D756B
        let expected: u64 = u64::from_le_bytes([0x6B, 0x75, 0x3D, 0xAE, 0x06, 0x70, 0x4B, 0xAD]);
        let actual = hash_key("012345678901234567890123456789012345678901234567890123456789012");
        assert_eq!(
            actual, expected,
            "MetroHash64 test vector mismatch: got {:#018x}, expected {:#018x}",
            actual, expected
        );
    }

    #[test]
    fn test_insertion_order_independence() {
        // Two instances with nodes added in different orders should return
        // the same result for the same key.
        let nodes: Vec<String> = (0..10).map(|i| format!("node-{}", i)).collect();

        let mut h1 = DoubleJumpHash::new();
        for node in &nodes {
            h1.add(node.clone());
        }

        // Reverse order
        let mut h2 = DoubleJumpHash::new();
        for node in nodes.iter().rev() {
            h2.add(node.clone());
        }

        // Both should return the same result for any key
        for i in 0..100 {
            let key = format!("test-key-{}", i);
            let r1 = h1.get(&key);
            let r2 = h2.get(&key);
            assert_eq!(
                r1, r2,
                "Insertion order affected result for key '{}': {:?} vs {:?}",
                key, r1, r2
            );
        }
    }

    #[test]
    fn test_get_with_string_key() {
        let mut h = DoubleJumpHash::new();
        for i in 0..10 {
            h.add(format!("node-{}", i));
        }

        // Verify get() returns a value for string keys
        let result = h.get("test-key");
        assert!(result.is_some(), "Expected Some for 'test-key'");

        // Verify determinism
        let result2 = h.get("test-key");
        assert_eq!(result, result2, "get() should be deterministic");
    }

    #[test]
    fn test_node_compatibility() {
        // Cross-implementation test: these expected values come directly
        // from running doublejump-node with 10 nodes (node-0..node-9).
        let mut h = DoubleJumpHash::new();
        for i in 0..10 {
            h.add(format!("node-{}", i));
        }

        assert_eq!(h.get("test-key").unwrap(), "node-7");
        assert_eq!(h.get("hello").unwrap(), "node-6");
        assert_eq!(h.get("world").unwrap(), "node-8");
        assert_eq!(h.get("foo").unwrap(), "node-4");
        assert_eq!(h.get("bar").unwrap(), "node-5");

        let expected = vec![
            ("key-0", "node-0"),
            ("key-1", "node-4"),
            ("key-2", "node-8"),
            ("key-3", "node-0"),
            ("key-4", "node-0"),
            ("key-5", "node-5"),
            ("key-6", "node-2"),
            ("key-7", "node-6"),
            ("key-8", "node-7"),
            ("key-9", "node-4"),
            ("key-10", "node-4"),
            ("key-11", "node-9"),
            ("key-12", "node-3"),
            ("key-13", "node-2"),
            ("key-14", "node-5"),
            ("key-15", "node-6"),
            ("key-16", "node-2"),
            ("key-17", "node-8"),
            ("key-18", "node-6"),
            ("key-19", "node-4"),
        ];

        for (key, expected_node) in &expected {
            assert_eq!(
                h.get(key).unwrap(),
                *expected_node,
                "Mismatch for key '{}'",
                key
            );
        }
    }

    #[test]
    fn test_shrink_syncs_compact_holder() {
        let mut h = DoubleJumpHash::new();
        for i in 0..10 {
            h.add(format!("node-{}", i));
        }

        h.remove(&"node-3".to_string());
        h.remove(&"node-7".to_string());
        h.shrink();

        // After shrink, compact should have the same items as loose
        let loose_items = h.loose.get_array();
        let mut compact_items = h.compact.a.clone();
        compact_items.sort();
        let mut loose_sorted = loose_items.clone();
        loose_sorted.sort();
        assert_eq!(
            loose_sorted, compact_items,
            "After shrink, loose and compact should have the same items"
        );
    }
}
