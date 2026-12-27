//! Grid/terrain-aware pathfinding, off-mesh links, cost zones, and steering agents for Zulvox (`v2.7.0`).

pub mod agent;
pub mod astar;
pub mod grid;

pub use agent::{NavAgentState, NavSteerOutput, compute_agent_steering};
pub use astar::{NavPathResult, find_path, find_path_dijkstra, smooth_path};
pub use grid::{NavCostZone, NavGrid, NavObstacle, NavOffMeshLink, NavSpan, NavSurface};
