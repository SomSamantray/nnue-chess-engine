// Fast multi-threaded Stockfish .binpack -> bulletformat (.data) converter for Hybrid Lc0 + S2 training.

use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

use bullet_lib::{
    game::formats::{
        bulletformat::{BulletFormat, ChessBoard},
        sfbinpack::chess::piece::Piece,
    },
    value::loader::{
        SfBinpackLoader,
        sfbinpack::{MoveType, TrainingDataEntry},
    },
};
use bullet_trainer::reader::DataReader;

fn keep_entry(entry: &TrainingDataEntry) -> bool {
    if entry.ply < 8 {
        return false;
    }
    if entry.score.abs() > 3000 {
        return false;
    }
    if entry.pos.is_checked(entry.pos.side_to_move()) {
        return false;
    }
    let mv = entry.mv;
    if mv.mtype() == MoveType::Promotion || mv.mtype() == MoveType::EnPassant {
        return false;
    }
    if entry.pos.piece_at(mv.to()) != Piece::none() {
        return false;
    }
    true
}

fn main() {
    let inp = env::var("BINPACK_IN").expect("Set BINPACK_IN to input .binpack file path");
    let out = env::var("BULLET_OUT").expect("Set BULLET_OUT to output .data file path");
    let max_positions: usize = env::var("MAX_POSITIONS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(720_000_000);
    let threads: usize = env::var("CONVERT_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);

    let out_file = File::create(&out).expect("Failed to create BULLET_OUT");
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, out_file);

    let loader = SfBinpackLoader::new(&inp, 256, threads, keep_entry);

    let mut written: usize = 0;
    let mut abs_score_sum: f64 = 0.0;
    let mut wdl_counts: [u64; 3] = [0; 3];
    let t0 = Instant::now();
    let mut next_log: usize = 50_000_000;

    loader.read_chunks(65536, |chunk: &[ChessBoard]| {
        let remaining = max_positions.saturating_sub(written);
        if remaining == 0 {
            return true;
        }
        let take = chunk.len().min(remaining);
        let slice = &chunk[..take];
        for board in slice {
            abs_score_sum += f64::from(board.score.abs());
            wdl_counts[board.result_idx()] += 1;
        }
        ChessBoard::write_to_bin(&mut writer, slice).expect("Write failed");
        written += take;
        if written >= next_log {
            let secs = t0.elapsed().as_secs_f64().max(0.001);
            println!(
                "Converted {:>11} / {:>11} ({:.1}M pos/s)",
                written,
                max_positions,
                (written as f64 / 1e6) / secs
            );
            next_log += 50_000_000;
        }
        written >= max_positions
    });

    writer.flush().expect("Flush failed");
    let mean_abs = if written > 0 { abs_score_sum / (written as f64) } else { 0.0 };
    let secs = t0.elapsed().as_secs_f64().max(0.001);
    println!(
        "DONE: {inp} -> {out} | written={written} ({:.2} GB) in {:.1}s | mean|cp|={mean_abs:.1} | L/D/W={}/{}/{}",
        (written as f64 * 32.0) / 1e9,
        secs,
        wdl_counts[0],
        wdl_counts[1],
        wdl_counts[2]
    );
}
