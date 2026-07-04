use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use engram_soma::ToolSpec;
use schemars::JsonSchema;
use serde_json::Value;

/// Build a [`ToolSpec`] whose JSON-Schema `parameters` is derived from a
/// schemars type `T`. The tool's argument struct is the single source of truth.
pub fn tool_spec<T: JsonSchema>(name: &str, description: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        description: description.to_string(),
        parameters: schemars::schema_for!(T).to_value(),
    }
}

/// A callable tool. `call` receives the parsed JSON arguments the model emitted
/// and returns a JSON result that is fed back to the model.
#[async_trait]
pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;
    async fn call(&self, args: Value) -> Result<Value>;
}

/// A set of tools advertised to the reasoner and dispatched by name.
#[derive(Default, Clone)]
pub struct ToolRegistry {
    tools: Vec<Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self { tools: Vec::new() }
    }

    pub fn register(&mut self, tool: Arc<dyn Tool>) -> &mut Self {
        self.tools.push(tool);
        self
    }

    pub fn with(mut self, tool: Arc<dyn Tool>) -> Self {
        self.tools.push(tool);
        self
    }

    pub fn extend(&mut self, tools: impl IntoIterator<Item = Arc<dyn Tool>>) {
        self.tools.extend(tools);
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        self.tools.iter().map(|t| t.spec()).collect()
    }

    /// Dispatch a tool call by name. Unknown names return an error the loop
    /// surfaces to the model in-band (so it can recover), not a hard failure.
    pub async fn dispatch(&self, name: &str, args: Value) -> Result<Value> {
        let tool = self
            .tools
            .iter()
            .find(|t| t.spec().name == name)
            .ok_or_else(|| anyhow::anyhow!("unknown tool '{name}'"))?;
        tool.call(args).await
    }
}
