use std::fs;
use std::io;
use std::path::Path;

#[path = "../../training/package.rs"]
mod python_package;

fn main() -> io::Result<()> {
    let launcher = std::env::current_exe()?;
    let profile = launcher.parent().expect("Cargo profile directory");
    let output = Path::new(env!("DUCK_DESKTOP_RELEASE_DIR"));
    let executable = format!("microduck-vision{}", std::env::consts::EXE_SUFFIX);

    fs::create_dir_all(output)?;
    let staged = output.join(&executable);
    let mut executable = fs::File::open(profile.join(executable))?;
    let mut options = fs::OpenOptions::new();
    options.write(true).create(true).truncate(false);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // A running release must fail before its Python sidecar is changed.
        options.share_mode(0);
    }
    let mut destination = options.open(&staged)?;
    python_package::copy_bundle(&profile.join("python"), &output.join("python"))?;
    destination.set_len(0)?;
    io::copy(&mut executable, &mut destination)?;
    destination.set_permissions(executable.metadata()?.permissions())?;
    println!("Desktop release: {}", staged.display());
    Ok(())
}
