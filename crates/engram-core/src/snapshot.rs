//! The Branch-Baum: snapshots are nodes in a tree, branches are children.
//!
//! A snapshot captures a point-in-time runtime state; branching from it creates
//! a child with its own continuation request. The whole session is the tree
//! (SPEC.md §10).

use serde::{Deserialize, Serialize};

/// One node in the branch tree. Heavy KV bytes live in a separate file on disk
/// (`kv_file`); the node itself stays light so the tree is cheap to load.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SnapshotNode {
    pub id: String,
    pub parent_id: Option<String>,
    pub token_ids: Vec<u32>,
    pub position: usize,
    pub rng_seed: u64,
    pub rng_draws: u64,
    /// Filename (relative to the store root) of the serialized KV-cache blob.
    pub kv_file: String,
    pub label: Option<String>,
}

/// The session's tree of snapshots.
#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct SnapshotTree {
    pub nodes: Vec<SnapshotNode>,
}

impl SnapshotTree {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, node: SnapshotNode) {
        self.nodes.push(node);
    }

    /// Insert `node`, replacing any existing node with the same id. Without
    /// this, re-snapshotting under an existing id leaves a stale duplicate
    /// whose metadata `get`/lookup would return ahead of the fresh node.
    pub fn upsert(&mut self, node: SnapshotNode) {
        self.nodes.retain(|n| n.id != node.id);
        self.nodes.push(node);
    }

    pub fn get(&self, id: &str) -> Option<&SnapshotNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    pub fn children_of<'a>(&'a self, id: &str) -> Vec<&'a SnapshotNode> {
        self.nodes
            .iter()
            .filter(|n| n.parent_id.as_deref() == Some(id))
            .collect()
    }

    pub fn roots(&self) -> Vec<&SnapshotNode> {
        self.nodes.iter().filter(|n| n.parent_id.is_none()).collect()
    }
}
