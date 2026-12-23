//! Grid/terrain-aware pathfinding and steering agents for Zulvox (Milestone 5).

pub mod agent;
pub mod astar;
pub mod grid;

pub use agent::{NavAgentState, NavSteerOutput, compute_agent_steering};
pub use astar::{NavPathResult, find_path, smooth_path};
pub use grid::{NavGrid, NavObstacle, NavSpan, NavSurface};
