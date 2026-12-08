#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Development tasks for bocr.

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(about = "bocr development tasks")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the workspace version.
    Version,
}

fn main() {
    match Cli::parse().command {
        Command::Version => println!("{}", env!("CARGO_PKG_VERSION")),
    }
}
