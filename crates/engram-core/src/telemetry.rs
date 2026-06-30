//! Telemetry Bus: fan-out of [`Event`]s to subscribed observers.
//!
//! Frontends subscribe an [`Observer`]; the core never knows who is listening.

use crate::protocol::Event;

/// A consumer of engram events (a Flight Deck, a logger, a recorder, …).
pub trait Observer {
    fn on_event(&mut self, event: &Event);
}

/// Simple synchronous pub/sub bus. Sufficient for the in-process MVP; a
/// channel/WebSocket transport can be slotted under the same `Event` schema
/// later without touching the core.
#[derive(Default)]
pub struct Bus {
    observers: Vec<Box<dyn Observer>>,
}

impl Bus {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn subscribe(&mut self, observer: Box<dyn Observer>) {
        self.observers.push(observer);
    }

    pub fn emit(&mut self, event: Event) {
        for observer in self.observers.iter_mut() {
            observer.on_event(&event);
        }
    }
}
