//! PackedSfenValue -> canonical shared HalfKP. Wire format checked against
//! YaneuraOu source/extra/sfen_packer.cpp (Huffman table and bit ordering).
//! No Position/legal-move machinery and no dependency beyond std.
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, Default)]
struct Symbol {
    bits: usize,
    kind: usize,
    promoted: bool,
    owner: usize,
}
struct Tables {
    board: [Symbol; 256],
    hand: [Symbol; 256],
}
impl Tables {
    fn new() -> Self {
        let mut t = Self {
            board: [Symbol::default(); 256],
            hand: [Symbol::default(); 256],
        };
        let code = [0, 1, 3, 11, 7, 31, 63, 15];
        let bits = [1, 2, 4, 4, 4, 6, 6, 5];
        for x in 0..256 {
            for k in 0..8 {
                if x & ((1 << bits[k]) - 1) == code[k] {
                    let promo = k != 0 && k != 7;
                    t.board[x] = Symbol {
                        bits: bits[k] + usize::from(k != 0) + usize::from(promo),
                        kind: k,
                        promoted: promo && (x >> bits[k]) & 1 != 0,
                        owner: if k == 0 {
                            0
                        } else {
                            (x >> (bits[k] + usize::from(promo))) & 1
                        },
                    };
                    break;
                }
            }
            for k in 1..8 {
                let b = bits[k] - 1;
                if x & ((1 << b) - 1) == code[k] >> 1 {
                    let promo = k != 7;
                    t.hand[x] = Symbol {
                        bits: b + 1 + usize::from(promo),
                        kind: k,
                        promoted: promo && (x >> b) & 1 != 0,
                        owner: (x >> (b + usize::from(promo))) & 1,
                    };
                    break;
                }
            }
        }
        t
    }
}
struct Bits {
    words: [u64; 5],
    pos: usize,
}
impl Bits {
    fn new(raw: &[u8]) -> Self {
        let mut words = [0; 5];
        for (i, w) in words[..4].iter_mut().enumerate() {
            *w = u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap());
        }
        Self { words, pos: 0 }
    }
    fn peek(&self) -> usize {
        let i = self.pos / 64;
        let shift = self.pos % 64;
        let mut v = self.words[i] >> shift;
        if shift > 56 {
            v |= self.words[i + 1] << (64 - shift);
        }
        (v & 255) as usize
    }
    fn take(&mut self, n: usize) -> usize {
        let v = self.peek() & ((1 << n) - 1);
        self.pos += n;
        v
    }
}
fn decode(raw: &[u8], t: &Tables) -> Result<([u16; 77], [u8; 2]), String> {
    let mut b = Bits::new(raw);
    let turn = b.take(1);
    let kings = [b.take(7), b.take(7)];
    if kings[0] >= 81 || kings[1] >= 81 || kings[0] == kings[1] {
        return Err("invalid/missing king".into());
    }
    let mut own = [0u16; 38];
    let mut opp = [0u16; 38];
    let mut n = 0;
    for sq in 0..81 {
        if kings.contains(&sq) {
            continue;
        }
        if b.pos >= 256 {
            return Err("truncated board".into());
        }
        let s = t.board[b.peek()];
        b.pos += s.bits;
        if s.kind == 0 {
            continue;
        }
        if n == 38 {
            return Err("more than 38 pieces; compact escape/layout required".into());
        }
        let kind = if s.promoted { s.kind + 6 } else { s.kind - 1 };
        let rel = s.owner ^ turn;
        let psq = if turn == 0 { sq } else { 80 - sq };
        own[n] = ((rel * 13 + kind) * 81 + psq) as u16;
        opp[n] = (((1 - rel) * 13 + kind) * 81 + 80 - psq) as u16;
        n += 1;
    }
    let mut hands = [[0usize; 8]; 2];
    while b.pos < 256 {
        let s = t.hand[b.peek()];
        if s.bits == 0 {
            return Err("invalid hand symbol".into());
        }
        b.pos += s.bits;
        if !s.promoted {
            hands[s.owner][s.kind] += 1;
        }
    }
    if b.pos != 256 {
        return Err("bitstream exceeds 256 bits".into());
    }
    let offsets = [0, 0, 18, 22, 26, 34, 36, 30];
    let max = [0, 18, 4, 4, 4, 2, 2, 4];
    for (color, hand) in hands.iter().enumerate() {
        for k in [1, 2, 3, 4, 7, 5, 6] {
            if hand[k] > max[k] {
                return Err("hand count out of range".into());
            }
            for slot in 0..hand[k] {
                if n == 38 {
                    return Err("more than 38 pieces; compact escape/layout required".into());
                }
                let rel = color ^ turn;
                own[n] = (2106 + rel * 38 + offsets[k] + slot) as u16;
                opp[n] = (2106 + (1 - rel) * 38 + offsets[k] + slot) as u16;
                n += 1;
            }
        }
    }
    if n != 38 {
        return Err(format!(
            "{n} non-king pieces; fixed 77 columns/zero escapes required"
        ));
    }
    own.sort_unstable();
    opp.sort_unstable();
    let mut codes = [0; 77];
    codes[..38].copy_from_slice(&own);
    codes[38] = 2182 + turn as u16;
    codes[39..].copy_from_slice(&opp);
    Ok((
        codes,
        [
            if turn == 0 { kings[0] } else { 80 - kings[1] } as u8,
            if turn == 0 { 80 - kings[1] } else { kings[0] } as u8,
        ],
    ))
}
#[cfg(unix)]
fn write_at(file: &File, bytes: &[u8], offset: u64) -> io::Result<()> {
    file.write_all_at(bytes, offset)
}
#[cfg(windows)]
fn write_at(file: &File, mut bytes: &[u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !bytes.is_empty() {
        match file.seek_write(bytes, offset) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => {
                bytes = &bytes[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}
fn npy(path: &Path, descr: &str, shape: &str, bytes: u64) -> io::Result<(File, u64)> {
    let mut f = OpenOptions::new()
        .write(true)
        .read(true)
        .create_new(true)
        .open(path)?;
    let dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    let len = (10 + dict.len() + 1).div_ceil(64) * 64 - 10;
    let header = format!("{dict:<width$}\n", width = len - 1);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(len as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    f.set_len(10 + len as u64 + bytes)?;
    Ok((f, 10 + len as u64))
}
pub fn run(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("usage: psv-compact INPUT OUTPUT_DIR [--lo N] [--hi N] [--threads N]".into());
    }
    let input = Path::new(&args[0]);
    let out = Path::new(&args[1]);
    let size = input.metadata().map_err(|e| e.to_string())?.len();
    if size % 40 != 0 {
        return Err("PSV size is not a multiple of 40".into());
    }
    let (mut lo, mut hi, mut threads) = (0u64, size / 40, 4usize);
    for pair in args[2..].chunks(2) {
        if pair.len() != 2 {
            return Err("missing option value".into());
        }
        match pair[0].as_str() {
            "--lo" => lo = pair[1].parse().map_err(|_| "invalid lo")?,
            "--hi" => hi = pair[1].parse().map_err(|_| "invalid hi")?,
            "--threads" => threads = pair[1].parse().map_err(|_| "invalid threads")?,
            _ => return Err(format!("unknown option {}", pair[0])),
        }
    }
    if lo >= hi || hi > size / 40 || threads == 0 || threads > 256 {
        return Err("invalid range or threads (1..256)".into());
    }
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::create_dir(out).map_err(|e| e.to_string())?;
    let n = hi - lo;
    let started = Instant::now();
    let work = || -> Result<(), String> {
        let files = [
            npy(
                &out.join("codes.npy"),
                "<u2",
                &format!("({n}, 77)"),
                n * 154,
            ),
            npy(&out.join("kings.npy"), "|u1", &format!("({n}, 2)"), n * 2),
            npy(&out.join("evals.npy"), "<i2", &format!("({n},)"), n * 2),
            npy(&out.join("wdl.npy"), "|i1", &format!("({n},)"), n),
        ]
        .into_iter()
        .collect::<io::Result<Vec<_>>>()
        .map_err(|e| e.to_string())?;
        let t = Tables::new();
        std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for thread in 0..threads {
                let files = &files;
                let t = &t;
                let a = n * thread as u64 / threads as u64;
                let z = n * (thread + 1) as u64 / threads as u64;
                workers.push(scope.spawn(move || -> Result<(), String> {
                    let mut source = File::open(input).map_err(|e| e.to_string())?;
                    source
                        .seek(SeekFrom::Start((lo + a) * 40))
                        .map_err(|e| e.to_string())?;
                    let mut raw = vec![0; 32768 * 40];
                    let mut blocks: Vec<Vec<u8>> = [154, 2, 2, 1]
                        .iter()
                        .map(|s| Vec::with_capacity(32768 * s))
                        .collect();
                    let mut start = a;
                    while start < z {
                        let rows = (z - start).min(32768) as usize;
                        source
                            .read_exact(&mut raw[..rows * 40])
                            .map_err(|e| e.to_string())?;
                        for v in &mut blocks {
                            v.clear();
                        }
                        for (i, r) in raw[..rows * 40].chunks_exact(40).enumerate() {
                            let (codes, kings) = decode(r, t)
                                .map_err(|e| format!("record {}: {e}", lo + start + i as u64))?;
                            if ![0u8, 1, 255].contains(&r[38]) {
                                return Err(format!(
                                    "record {}: invalid WDL",
                                    lo + start + i as u64
                                ));
                            }
                            for c in codes {
                                blocks[0].extend_from_slice(&c.to_le_bytes());
                            }
                            blocks[1].extend_from_slice(&kings);
                            blocks[2].extend_from_slice(&r[32..34]);
                            blocks[3].push(r[38]);
                        }
                        for (j, stride) in [154, 2, 2, 1].iter().enumerate() {
                            write_at(&files[j].0, &blocks[j], files[j].1 + start * stride)
                                .map_err(|e| e.to_string())?;
                        }
                        start += rows as u64;
                    }
                    Ok(())
                }));
            }
            for worker in workers {
                worker.join().map_err(|_| "decoder worker panicked")??;
            }
            Ok::<(), String>(())
        })?;
        Ok(())
    };
    // A success marker is published only after all workers finish. Never accept partial output.
    if let Err(error) = work() {
        let _ = fs::remove_dir_all(out);
        return Err(error);
    }
    fs::write(
        out.join("decoded.json"),
        format!("{{\"rows\":{n},\"escapes\":0}}\n"),
    )
    .map_err(|e| e.to_string())?;
    let peak_rss = fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|line| line.starts_with("VmHWM:"))
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
        })
        .unwrap_or(0);
    eprintln!("psv_compact rows={n} threads={threads} seconds={:.6} rows_per_sec={:.0} escapes=0 peak_rss_kib={peak_rss}", started.elapsed().as_secs_f64(), n as f64/started.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_missing_kings() {
        assert!(decode(&[0; 40], &Tables::new()).is_err());
    }
    #[test]
    fn tables_cover_every_prefix() {
        let t = Tables::new();
        assert!(t.board.iter().all(|s| s.bits > 0 && s.bits <= 8));
        assert!(t.hand.iter().all(|s| s.bits > 0 && s.bits <= 7));
    }
}
