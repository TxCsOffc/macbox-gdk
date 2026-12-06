//! Entry hooks that write values into a function's argument (Mac port).
//!
//! `MACBOX_TITLE_HOOKS=<file>` names a list, made by the user outside this
//! repository, of function entries of the title's image and what to write
//! into the memory one of their arguments points at before the function
//! runs. It is for a setting the title keeps in a block it hands to one
//! function (an output size, a frame cap) and offers no other way to change.
//! Nothing about any title is in this code: the addresses, the bytes that
//! must be there and the values all come from the file, and a hook whose
//! entry bytes differ (another build) is refused.
//!
//! One hook per `hook` line, its writes on the `poke` lines after it. A
//! `patch` line replaces bytes in the image outright, after checking the old
//! ones (a constant the title bakes into its code). Blank lines and `#`
//! comments are ignored:
//!
//! ```text
//! hook <rva> <steal> <entry bytes in hex>
//! poke <arg> <offset> u32|u8 <value>
//! patch <rva> <old bytes in hex> <new bytes in hex>
//! ```
//!
//! `rva` and `offset` are hex (`0x` optional), `value` decimal or `0x` hex,
//! `arg` is 1 to 4 (the first four integer arguments: rcx, rdx, r8, r9).
//! `steal` is how many bytes at the entry the hook moves into its own code;
//! it must be at least 5 (the size of the jump that replaces them), end
//! between two instructions, and cover only instructions that mean the same
//! wherever they are (pushes, register moves; nothing relative to the
//! instruction pointer). The entry bytes list is checked against the image
//! in full (it may be longer than `steal`, to pin the build down).
//!
//! The hook is a stub next to the image: the writes, the stolen bytes, a jump
//! back past them. The writes use only `rcx`, `rdx`, `r8` and `r9` as the
//! base of the memory they write, and change no register or flag the
//! function reads (a store to memory changes none).

use std::fmt::Write as _;

/// One write: `size` (1 or 4) bytes of `value` at `[arg + offset]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Poke {
    pub arg: u8,
    pub offset: i32,
    pub size: u8,
    pub value: u32,
}

/// One hooked function entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hook {
    pub rva: u32,
    pub steal: usize,
    pub expect: Vec<u8>,
    pub pokes: Vec<Poke>,
}

/// A fixed replacement of bytes in the image, made only if the old ones are
/// there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodePatch {
    pub rva: u32,
    pub old: Vec<u8>,
    pub new: Vec<u8>,
}

/// What a file lists.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Listing {
    pub hooks: Vec<Hook>,
    pub patches: Vec<CodePatch>,
}

fn number(token: &str, what: &str, line: usize) -> Result<u64, String> {
    let (digits, radix) = match token.strip_prefix("0x") {
        Some(rest) => (rest, 16),
        None => (token, 10),
    };
    u64::from_str_radix(digits, radix).map_err(|_| format!("line {line}: {what} `{token}` is not a number"))
}

fn hex_number(token: &str, what: &str, line: usize) -> Result<u64, String> {
    let digits = token.strip_prefix("0x").unwrap_or(token);
    u64::from_str_radix(digits, 16).map_err(|_| format!("line {line}: {what} `{token}` is not hex"))
}

fn hex_bytes(token: &str, line: usize) -> Result<Vec<u8>, String> {
    let digits = token.strip_prefix("0x").unwrap_or(token);
    if digits.is_empty() || digits.len() % 2 != 0 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("line {line}: entry bytes `{token}` are not whole hex bytes"));
    }
    Ok((0..digits.len() / 2)
        .map(|i| u8::from_str_radix(&digits[2 * i..2 * i + 2], 16).expect("checked"))
        .collect())
}

/// The hooks and patches a file lists.
pub fn parse(text: &str) -> Result<Listing, String> {
    let mut hooks: Vec<Hook> = Vec::new();
    let mut patches: Vec<CodePatch> = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let content = raw.split('#').next().unwrap_or("").trim();
        if content.is_empty() {
            continue;
        }
        let words: Vec<&str> = content.split_whitespace().collect();
        match words.as_slice() {
            ["hook", rva, steal, bytes] => {
                let rva = u32::try_from(hex_number(rva, "rva", line)?)
                    .map_err(|_| format!("line {line}: rva does not fit 32 bits"))?;
                let steal = number(steal, "steal", line)? as usize;
                let expect = hex_bytes(bytes, line)?;
                if steal < 5 || steal > expect.len() {
                    return Err(format!(
                        "line {line}: steal {steal} must be 5 to the {} entry bytes given",
                        expect.len()
                    ));
                }
                hooks.push(Hook { rva, steal, expect, pokes: Vec::new() });
            }
            ["poke", arg, offset, kind, value] => {
                let hook = hooks.last_mut().ok_or(format!("line {line}: `poke` before any `hook`"))?;
                let arg = number(arg, "arg", line)?;
                if !(1..=4).contains(&arg) {
                    return Err(format!("line {line}: arg {arg} is not 1 to 4"));
                }
                let offset = i32::try_from(hex_number(offset, "offset", line)?)
                    .map_err(|_| format!("line {line}: offset does not fit 31 bits"))?;
                let (size, max) = match *kind {
                    "u32" => (4, u64::from(u32::MAX)),
                    "u8" => (1, u64::from(u8::MAX)),
                    other => return Err(format!("line {line}: kind `{other}` is not u32 or u8")),
                };
                let value = number(value, "value", line)?;
                if value > max {
                    return Err(format!("line {line}: value {value} does not fit {kind}"));
                }
                hook.pokes.push(Poke { arg: arg as u8, offset, size, value: value as u32 });
            }
            ["patch", rva, old, new] => {
                let rva = u32::try_from(hex_number(rva, "rva", line)?)
                    .map_err(|_| format!("line {line}: rva does not fit 32 bits"))?;
                let (old, new) = (hex_bytes(old, line)?, hex_bytes(new, line)?);
                if old.len() != new.len() {
                    return Err(format!("line {line}: the old and new bytes differ in length"));
                }
                patches.push(CodePatch { rva, old, new });
            }
            _ => {
                return Err(format!(
                    "line {line}: expected `hook <rva> <steal> <bytes>`, `poke <arg> <offset> u32|u8 <value>` or `patch <rva> <old> <new>`"
                ));
            }
        }
    }
    Ok(Listing { hooks, patches })
}

/// The machine code of a hook's stub: the writes, the stolen bytes, and a
/// jump to `resume` (the entry plus the stolen bytes).
pub fn stub(hook: &Hook, resume: u64) -> Vec<u8> {
    let mut code = Vec::new();
    for p in &hook.pokes {
        // mov [reg + disp32], imm: rcx and rdx need no prefix, r8 and r9
        // REX.B; the base register's low bits go in the ModRM's r/m.
        let (rex, rm) = match p.arg {
            1 => (None, 1u8),
            2 => (None, 2),
            3 => (Some(0x41u8), 0),
            _ => (Some(0x41), 1),
        };
        code.extend(rex);
        code.push(if p.size == 4 { 0xc7 } else { 0xc6 });
        code.push(0x80 | rm);
        code.extend_from_slice(&p.offset.to_le_bytes());
        if p.size == 4 {
            code.extend_from_slice(&p.value.to_le_bytes());
        } else {
            code.push(p.value as u8);
        }
    }
    code.extend_from_slice(&hook.expect[..hook.steal]);
    // jmp [rip + 0]; the target follows.
    code.extend_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    code.extend_from_slice(&resume.to_le_bytes());
    code
}

/// A one-line account of a hook, for the log.
pub fn describe(hook: &Hook) -> String {
    let mut s = format!("rva {:#x}:", hook.rva);
    for p in &hook.pokes {
        let _ = write!(s, " arg{}+{:#x}={}", p.arg, p.offset, p.value);
    }
    s
}

/// Installs the hooks of the file at `path` in the image mapped at `base`
/// (`image_size` bytes), before any title thread runs. Returns how many were
/// installed and how many were refused (entry bytes differ, no room).
#[cfg(windows)]
pub fn apply_file(base: usize, image_size: usize, path: &std::path::Path) -> Result<(usize, usize), String> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualFree, MEM_RELEASE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let Listing { hooks, patches } = parse(&text)?;
    // The fixed patches first: they touch no stub.
    let (mut installed, mut refused) = (0usize, 0usize);
    for patch in &patches {
        if crate::patch_code(base as u64, patch.rva, &patch.old, &patch.new) {
            tracing::info!(rva = format_args!("{:#x}", patch.rva), bytes = patch.new.len(), "title patch made");
            installed += 1;
        } else {
            tracing::warn!(rva = format_args!("{:#x}", patch.rva), "title patch refused: the old bytes are not there");
            refused += 1;
        }
    }
    if hooks.is_empty() {
        return Ok((installed, refused));
    }
    // One 16-byte-aligned slot a hook, sized for its stub.
    let sizes: Vec<usize> = hooks.iter().map(|h| stub(h, 0).len().next_multiple_of(16)).collect();
    let total: usize = sizes.iter().sum();
    let pool = crate::tls::near_image(base, image_size, total).map_err(|e| e.to_string())?;
    let (mut pending, mut at) = (Vec::new(), 0usize);
    for (hook, size) in hooks.iter().zip(&sizes) {
        let entry = base + hook.rva as usize;
        let in_image = (hook.rva as usize)
            .checked_add(hook.expect.len())
            .is_some_and(|end| end <= image_size);
        // SAFETY: inside the mapped image, checked just above.
        let found = in_image.then(|| unsafe { std::slice::from_raw_parts(entry as *const u8, hook.expect.len()) });
        if found != Some(&hook.expect[..]) {
            tracing::warn!(hook = %describe(hook), "title hook refused: the entry bytes are not the listed ones");
            refused += 1;
            at += size;
            continue;
        }
        let start = pool as usize + at;
        let code = stub(hook, (entry + hook.steal) as u64);
        let Some(branch) = crate::masked::jump(entry as u64, hook.steal, start as u64) else {
            tracing::warn!(hook = %describe(hook), "title hook refused: the stub is out of reach of the entry");
            refused += 1;
            at += size;
            continue;
        };
        // SAFETY: this slot is ours, writable, and sized for the stub.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), start as *mut u8, code.len()) };
        pending.push((hook, branch));
        at += size;
    }
    let mut protection = 0;
    // SAFETY: change and flush all new code before publishing a branch to it.
    let ready = !pending.is_empty()
        && unsafe {
            VirtualProtect(pool.cast(), total, PAGE_EXECUTE_READ, &mut protection) != 0
                && FlushInstructionCache(GetCurrentProcess(), pool.cast(), total) != 0
        };
    let mut hooked = 0usize;
    if ready {
        for (hook, branch) in &pending {
            if crate::patch_code(base as u64, hook.rva, &hook.expect[..hook.steal], branch) {
                tracing::info!(hook = %describe(hook), "title hook installed");
                hooked += 1;
            } else {
                refused += 1;
            }
        }
    } else {
        refused += pending.len();
    }
    installed += hooked;
    if hooked == 0 {
        // SAFETY: no title instruction references this allocation.
        unsafe { VirtualFree(pool.cast(), 0, MEM_RELEASE) };
    }
    Ok((installed, refused))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "\
# a comment
hook 0x1d70c40 6 415741564155415456575553   # entry
poke 2 654 u32 1920
poke 2 0x658 u32 1080
poke 2 638 u8 1
hook 20 5 4883ec2890
poke 4 0 u32 0xdeadbeef
";

    #[test]
    fn a_file_parses_into_hooks_and_pokes() {
        let hooks = parse(SAMPLE).unwrap().hooks;
        assert_eq!(hooks.len(), 2);
        assert_eq!((hooks[0].rva, hooks[0].steal, hooks[0].expect.len()), (0x1d70c40, 6, 12));
        assert_eq!(
            hooks[0].pokes,
            [
                Poke { arg: 2, offset: 0x654, size: 4, value: 1920 },
                Poke { arg: 2, offset: 0x658, size: 4, value: 1080 },
                Poke { arg: 2, offset: 0x638, size: 1, value: 1 },
            ]
        );
        assert_eq!(hooks[1].pokes, [Poke { arg: 4, offset: 0, size: 4, value: 0xdead_beef }]);
    }

    #[test]
    fn a_patch_line_lists_old_and_new_bytes() {
        let listing = parse("patch 0x247ad4a b900000004 b900000a05").unwrap();
        assert_eq!(
            listing.patches,
            [CodePatch { rva: 0x247ad4a, old: vec![0xb9, 0, 0, 0, 4], new: vec![0xb9, 0, 0, 0x0a, 5] }]
        );
        assert!(listing.hooks.is_empty());
    }

    #[test]
    fn a_bad_line_names_its_number() {
        for (text, needle) in [
            ("poke 2 0 u32 1", "line 1: `poke` before any `hook`"),
            ("hook 10 4 4883ec28", "line 1: steal 4 must be 5"),
            ("hook 10 5 4883ec", "line 1: steal 5 must be 5 to the 3"),
            ("hook 10 5 4883ec2", "not whole hex bytes"),
            ("hook 10 5 4883ec2890\npoke 5 0 u32 1", "line 2: arg 5"),
            ("hook 10 5 4883ec2890\npoke 1 0 u8 300", "does not fit u8"),
            ("hook 10 5 4883ec2890\npoke 1 0 u16 1", "not u32 or u8"),
            ("patch 10 aabb cc", "differ in length"),
            ("nonsense", "expected `hook"),
        ] {
            let e = parse(text).unwrap_err();
            assert!(e.contains(needle), "{text:?}: {e}");
        }
    }

    #[test]
    fn the_stub_writes_then_runs_the_stolen_bytes_then_jumps_back() {
        let hooks = parse("hook 20 5 4883ec2890aa\npoke 2 654 u32 1920\npoke 3 8 u8 7\npoke 1 0 u32 1\npoke 4 10 u32 2").unwrap().hooks;
        let code = stub(&hooks[0], 0x1122_3344_5566_7788);
        let mut want = Vec::new();
        want.extend([0xc7, 0x82, 0x54, 0x06, 0, 0, 0x80, 0x07, 0, 0]); // mov dword [rdx+654h], 1920
        want.extend([0x41, 0xc6, 0x80, 0x08, 0, 0, 0, 7]); // mov byte [r8+8], 7
        want.extend([0xc7, 0x81, 0, 0, 0, 0, 1, 0, 0, 0]); // mov dword [rcx+0], 1
        want.extend([0x41, 0xc7, 0x81, 0x10, 0, 0, 0, 2, 0, 0, 0]); // mov dword [r9+10h], 2
        want.extend([0x48, 0x83, 0xec, 0x28, 0x90]); // the five stolen bytes
        want.extend([0xff, 0x25, 0, 0, 0, 0]);
        want.extend(0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(code, want);
    }

    #[test]
    fn the_branch_over_the_entry_is_as_long_as_the_stolen_bytes() {
        let branch = crate::masked::jump(0x1000, 6, 0x2000).unwrap();
        assert_eq!(branch.len(), 6);
        assert_eq!(branch[0], 0xe9);
        assert_eq!(i32::from_le_bytes(branch[1..5].try_into().unwrap()), 0x2000 - 0x1005);
        assert_eq!(branch[5], 0x90);
    }

    #[cfg(windows)]
    #[test]
    fn a_hooked_function_sees_the_written_values() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        // fn(rcx, rdx) -> eax: sub rsp,28h; nop; mov eax,[rdx+8]; add rsp,28h; ret
        let function: [u8; 13] = [0x48, 0x83, 0xec, 0x28, 0x90, 0x8b, 0x42, 0x08, 0x48, 0x83, 0xc4, 0x28, 0xc3];
        let size = 0x1_0000;
        // SAFETY: a fresh executable allocation standing in for an image.
        let image = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as usize;
        assert_ne!(image, 0);
        let rva = 0x100usize;
        // SAFETY: inside the allocation.
        unsafe { std::ptr::copy_nonoverlapping(function.as_ptr(), (image + rva) as *mut u8, function.len()) };
        let call = |block: &mut [u32; 4]| -> u32 {
            // SAFETY: the function above, taking a pointer in its second argument.
            let f: extern "system" fn(usize, *mut u32) -> u32 = unsafe { std::mem::transmute(image + rva) };
            f(0, block.as_mut_ptr())
        };
        let mut block = [0, 0, 5, 0];
        assert_eq!(call(&mut block), 5, "unhooked");
        let dir = std::env::temp_dir().join(format!("gdk-hooks-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wrong = dir.join("wrong");
        std::fs::write(&wrong, format!("hook {rva:x} 5 4883ec2891\npoke 2 8 u32 1")).unwrap();
        assert_eq!(apply_file(image, size, &wrong).unwrap(), (0, 1), "other bytes are refused");
        let good = dir.join("good");
        std::fs::write(&good, format!("hook {rva:x} 5 4883ec28908b4208\npoke 2 8 u32 777\npoke 2 c u32 99")).unwrap();
        assert_eq!(apply_file(image, size, &good).unwrap(), (1, 0));
        let mut block = [0, 0, 5, 0];
        assert_eq!(call(&mut block), 777, "the function reads what the hook wrote");
        assert_eq!(block, [0, 0, 777, 99]);
        // A fixed patch: the displacement of the load becomes 0xc, the second poke's slot.
        let patch = dir.join("patch");
        std::fs::write(&patch, format!("patch {:x} 8b4208 8b420c\npatch {:x} ff ff", rva + 3000, rva + 5000)).unwrap();
        assert_eq!(apply_file(image, size, &patch).unwrap(), (0, 2), "old bytes that are not there are refused");
        std::fs::write(&patch, format!("patch {:x} 4883ec2890 4883ec2890", rva + 900)).unwrap();
        assert_eq!(apply_file(image, size, &patch).unwrap(), (0, 1), "bytes not at the address are refused");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
