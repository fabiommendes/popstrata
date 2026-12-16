use std::process::ExitCode;

fn main() -> ExitCode {
    popstrata::cli::main(std::env::args_os()).into()
}
