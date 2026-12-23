use std::net::IpAddr;
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use rmcp::ServiceExt;
use rmcp::transport::stdio;
use zulvox_mcp::http::{HttpServerConfig, start_http_server};
use zulvox_mcp::install::{InstallClient, InstallOptions, InstallTransport, run_install};
use zulvox_mcp::server::ZulvoxMcpServer;
use zulvox_mcp::tools::ToolSeparator;

#[derive(Debug, Parser)]
#[command(
    name = "zulvox-mcp",
    version,
    about = "Native Zulvox MCP server over stdio and Streamable HTTP"
)]
struct Cli {
    /// Separator used in advertised MCP tool names (`underscore` for host compatibility, `dot` for legacy).
    #[arg(long, value_enum, global = true, default_value_t = ToolSeparator::Underscore)]
    tool_separator: ToolSeparator,
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run the Zulvox MCP server over stdio (default) or Streamable HTTP (--http).
    Serve {
        /// Serve MCP over Streamable HTTP instead of stdio.
        #[arg(long)]
        http: bool,
        /// Interface IP to bind when --http is enabled.
        #[arg(long, default_value = "127.0.0.1")]
        bind: IpAddr,
        /// TCP port to bind when --http is enabled.
        #[arg(long, default_value_t = 7777)]
        port: u16,
        /// Allow binding to non-loopback interfaces and disable loopback Host/Origin checks.
        #[arg(long)]
        allow_non_loopback: bool,
    },
    /// Install Zulvox MCP server config (and optional Antigravity skill) into client configs.
    Install {
        /// Target MCP client configuration(s).
        #[arg(long, value_enum, default_value_t = InstallClient::Antigravity)]
        client: InstallClient,
        /// Transport mode written into client MCP configs.
        #[arg(long, value_enum, default_value_t = InstallTransport::Stdio)]
        transport: InstallTransport,
        /// Streamable HTTP endpoint URL when --transport http is used.
        #[arg(long)]
        http_url: Option<String>,
        /// Explicit zulvox-mcp binary path for stdio config entries.
        #[arg(long)]
        bin: Option<PathBuf>,
        /// Override config directory (useful for isolated or custom installs).
        #[arg(long)]
        config_dir: Option<PathBuf>,
        /// Install the embedded zulvox SKILL.md alongside the MCP config.
        #[arg(long, conflicts_with = "no_skill")]
        with_skill: bool,
        /// Skip installing the embedded zulvox SKILL.md.
        #[arg(long, conflicts_with = "with_skill")]
        no_skill: bool,
        /// Print planned file paths and payloads without writing to disk.
        #[arg(long)]
        dry_run: bool,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
}

async fn run_stdio(tool_separator: ToolSeparator) -> Result<(), Box<dyn std::error::Error>> {
    let handler = ZulvoxMcpServer::with_separator(tool_separator);
    let server = handler.clone().serve(stdio()).await?;
    server.waiting().await?;
    handler.leave_service().await;
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Strictly send all logs to stderr so MCP JSON-RPC frames / ready lines on stdout stay clean.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let cli = Cli::parse();
    let sep = cli.tool_separator;
    match cli.command {
        None => run_stdio(sep).await?,
        Some(Commands::Serve {
            http,
            bind,
            port,
            allow_non_loopback,
        }) => {
            if http {
                let running = start_http_server(HttpServerConfig {
                    bind_ip: bind,
                    port,
                    allow_non_loopback,
                    print_ready_line: true,
                    tool_separator: sep,
                })
                .await?;
                let _ = tokio::signal::ctrl_c().await;
                running.shutdown();
                running.wait().await;
            } else {
                run_stdio(sep).await?;
            }
        }
        Some(Commands::Install {
            client,
            transport,
            http_url,
            bin,
            config_dir,
            with_skill,
            no_skill,
            dry_run,
            json,
        }) => {
            let report = run_install(&InstallOptions {
                client,
                transport,
                http_url,
                bin_path: bin,
                config_dir,
                with_skill,
                no_skill,
                dry_run,
            })?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                let mode = if report.dry_run { "dry-run" } else { "applied" };
                println!("zulvox-mcp install ({mode}):");
                for f in &report.files {
                    let status = if report.dry_run {
                        "planned"
                    } else if f.unchanged {
                        "unchanged"
                    } else {
                        "written"
                    };
                    println!("  [{status}] {} ({})", f.path, f.kind);
                }
            }
        }
    }
    Ok(())
}
