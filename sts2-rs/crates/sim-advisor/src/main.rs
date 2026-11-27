//! `SimAdvisor`: the live-game advisor the Spire Mentor mod launches
//! (GH #1426). The command line is [`sim_advisor::cli`].

mod allocator;

fn main() -> std::process::ExitCode {
    allocator::never_purge();
    sim_advisor::cli::main()
}
