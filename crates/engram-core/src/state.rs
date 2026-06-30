//! State Manager: persist a [`RuntimeState`] and the [`SnapshotTree`] to disk.
//!
//! Layout under the store root:
//!   tree.json        — the branch tree (light metadata)
//!   <id>.kv          — the opaque KV blob for snapshot <id>
//!
//! Used from Slice 1 onward; defined here so the contract is stable.

use crate::backend::RuntimeState;
use crate::snapshot::{SnapshotNode, SnapshotTree};
use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};

pub struct SnapshotStore {
    root: PathBuf,
    pub tree: SnapshotTree,
}

impl SnapshotStore {
    /// Open (or initialize) a store at `root`, loading an existing `tree.json`.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root).with_context(|| format!("create store dir {root:?}"))?;
        let tree_path = root.join("tree.json");
        let tree = if tree_path.exists() {
            let bytes = fs::read(&tree_path)?;
            serde_json::from_slice(&bytes).context("parse tree.json")?
        } else {
            SnapshotTree::new()
        };
        Ok(Self { root, tree })
    }

    fn tree_path(&self) -> PathBuf {
        self.root.join("tree.json")
    }

    pub fn save_tree(&self) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(&self.tree)?;
        fs::write(self.tree_path(), bytes).context("write tree.json")?;
        Ok(())
    }

    /// Persist a runtime state as a new node `id` (child of `parent_id`).
    pub fn write_state(
        &mut self,
        id: &str,
        parent_id: Option<String>,
        state: &RuntimeState,
        label: Option<String>,
    ) -> Result<SnapshotNode> {
        let kv_file = format!("{id}.kv");
        fs::write(self.root.join(&kv_file), &state.kv_blob)
            .with_context(|| format!("write kv blob {kv_file}"))?;
        let node = SnapshotNode {
            id: id.to_string(),
            parent_id,
            token_ids: state.token_ids.clone(),
            position: state.position,
            rng_seed: state.rng_seed,
            rng_draws: state.rng_draws,
            kv_file,
            label,
        };
        self.tree.upsert(node.clone());
        self.save_tree()?;
        Ok(node)
    }

    /// Reconstruct the [`RuntimeState`] for node `id`.
    pub fn read_state(&self, id: &str) -> Result<RuntimeState> {
        let node = self
            .tree
            .get(id)
            .with_context(|| format!("unknown snapshot id {id}"))?;
        let kv_blob = fs::read(self.root.join(&node.kv_file))
            .with_context(|| format!("read kv blob {}", node.kv_file))?;
        Ok(RuntimeState {
            schema_version: crate::SNAPSHOT_SCHEMA_VERSION,
            token_ids: node.token_ids.clone(),
            position: node.position,
            rng_seed: node.rng_seed,
            rng_draws: node.rng_draws,
            kv_blob,
        })
    }
}
