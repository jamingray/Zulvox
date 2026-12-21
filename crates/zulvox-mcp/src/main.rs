mod server;
mod tools;
mod worker;

use rmcp::ServiceExt;
use rmcp::transport::stdio;

use crate::server::ZulvoxMcpServer;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Strictly send all logs to stderr so MCP JSON-RPC frames on stdout stay uncontaminated.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let handler = ZulvoxMcpServer::new();
    let server = handler.clone().serve(stdio()).await?;
    server.waiting().await?;
    handler.leave_service().await;
    Ok(())
}
