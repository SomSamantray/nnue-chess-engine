// jw1912/bullet CUDA trainer for NNUEV3:
//   (768 x 16 Horizontal-Mirrored King Buckets -> 1024) x 2
//   -> Pairwise CReLU (512 pairs/perspective = 1024) -> 8 Output Buckets
//   with Virtual 768-feature Input Factoriser (l0f) folded into l0w on export.
//
// Usage:
//   BULLET_DATA_FILES="file1.data,file2.data" \
//   BULLET_SUPERBATCHES=300 \
//   BULLET_OUTPUT_DIR="checkpoints" \
//   cargo run --release --example v3_trainer

use std::env;

use bullet_lib::{
    game::{
        inputs::{ChessBucketsMirrored, get_num_buckets},
        outputs::MaterialCount,
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};

const HL_SIZE: usize = 1024;
const NUM_OUTPUT_BUCKETS: usize = 8;
const QA: i16 = 255;
const QB: i16 = 64;

#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  9, 10, 11,
     8,  9, 10, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];

const NUM_INPUT_BUCKETS: usize = get_num_buckets(&BUCKET_LAYOUT);

fn main() {
    let data_env = env::var("BULLET_DATA_FILES")
        .expect("Set BULLET_DATA_FILES to comma-separated .data file paths");
    let data_files: Vec<String> = data_env
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    assert!(!data_files.is_empty(), "BULLET_DATA_FILES must list at least one file");

    let superbatches: usize = env::var("BULLET_SUPERBATCHES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let batches_per_superbatch: usize = env::var("BULLET_BATCHES_PER_SB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6104); // 6104 * 16384 = ~100M positions per superbatch? Wait: 6104 * 16384 = 100M / 10 = 10M? 6104*16384 = 100,007,936!
    let save_rate: usize = env::var("BULLET_SAVE_RATE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let net_id = env::var("BULLET_NET_ID").unwrap_or_else(|_| "nnue_v3".to_string());
    let output_dir = env::var("BULLET_OUTPUT_DIR").unwrap_or_else(|_| "checkpoints".to_string());
    let resume_from = env::var("BULLET_RESUME_DIR").ok().filter(|s| !s.is_empty());
    let start_sb: usize = env::var("BULLET_START_SB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);

    let initial_lr = 0.001f32;
    let final_lr = 0.00001f32;

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            // Fold virtual factoriser weights (l0f) into every king bucket of l0w
            SavedFormat::id("l0w")
                .transform(|store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(NUM_INPUT_BUCKETS);
                    weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                })
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
            SavedFormat::id("l1b").round().quantise::<i32>(i32::from(QA) * i32::from(QB)),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            // Virtual shared 768-feature factoriser
            let l0f = builder.new_weights("l0f", Shape::new(HL_SIZE, 768), InitSettings::Zeroed);
            let expanded_factoriser = l0f.repeat(NUM_INPUT_BUCKETS);

            // Feature transformer: 768 * 16 -> 1024
            let mut l0 = builder.new_affine("l0", 768 * NUM_INPUT_BUCKETS, HL_SIZE);
            l0.weights = l0.weights + expanded_factoriser;

            // Pairwise CReLU halves output dimension per perspective: 2 * (1024 / 2) = 1024
            let l1 = builder.new_affine("l1", HL_SIZE, NUM_OUTPUT_BUCKETS);

            let stm_act = l0.forward(stm_inputs).crelu();
            let ntm_act = l0.forward(ntm_inputs).crelu();
            let stm_pw = stm_act.pairwise_mul();
            let ntm_pw = ntm_act.pairwise_mul();
            let hidden = stm_pw.concat(ntm_pw);
            l1.forward(hidden).select(output_buckets)
        });

    // Strict clipping ensures l0w + l0f stays well inside int16 range and l1w inside [-127, 127] fast SIMD path
    let ft_clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    let out_clip = AdamWParams { max_weight: 1.98, min_weight: -1.98, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", ft_clip);
    trainer.optimiser.set_params_for_weight("l0f", ft_clip);
    trainer.optimiser.set_params_for_weight("l1w", out_clip);

    if let Some(ref ckpt) = resume_from {
        println!("Resuming bullet trainer from checkpoint: {ckpt}");
        trainer.load_from_checkpoint(ckpt);
    }

    let schedule = TrainingSchedule {
        net_id,
        eval_scale: 400.0,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch,
            start_superbatch: start_sb,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl::LinearWDL { start: 0.25, end: 0.50 },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr,
            final_lr,
            final_superbatch: superbatches,
        },
        save_rate,
    };

    let settings = LocalSettings {
        threads: 2,
        test_set: None,
        output_directory: &output_dir,
        batch_queue_size: 32,
    };

    let file_refs: Vec<&str> = data_files.iter().map(String::as_str).collect();
    let dataloader = DirectSequentialDataLoader::new(&file_refs);

    trainer.run(&schedule, &settings, &dataloader);
}
