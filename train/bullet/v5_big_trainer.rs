// jw1912/bullet CUDA trainer for NNUEV5 Big Network:
//   (768 x 32 Horizontal-Mirrored King Buckets -> L1=1024 or 1536) x 2
//   -> Pairwise CReLU -> L1 (H -> L2=16, 8 output buckets) + direct linear skip from channel 0
//   -> SCReLU -> L2 (16 -> L3=32, 8 output buckets)
//   -> SCReLU -> L3 (32 -> 1, 8 output buckets) + skip
//   with Virtual 768-feature Input Factoriser (l0f) folded into l0w on save
//   and sparsity-promoting weight decay on l0 + configurable LR/WDL for RL fine-tuning.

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

const L2_SIZE: usize = 16;
const L3_SIZE: usize = 32;
const NUM_OUTPUT_BUCKETS: usize = 8;
const QA: i16 = 255;

// Full 32 horizontal-mirrored king buckets (one unique bucket per mirrored king square)
#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  9, 10, 11,
    12, 13, 14, 15,
    16, 17, 18, 19,
    20, 21, 22, 23,
    24, 25, 26, 27,
    28, 29, 30, 31,
];

const NUM_INPUT_BUCKETS: usize = get_num_buckets(&BUCKET_LAYOUT);

fn env_usize(key: &str, default: usize) -> usize {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn env_f32(key: &str, default: f32) -> f32 {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn main() {
    let data_env = env::var("BULLET_DATA_FILES")
        .expect("Set BULLET_DATA_FILES to comma-separated .data file paths");
    let data_files: Vec<String> = data_env
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    assert!(!data_files.is_empty(), "BULLET_DATA_FILES must list at least one file");

    let hl_size = env_usize("BULLET_HL_SIZE", 1024);
    assert!(hl_size == 1024 || hl_size == 1536, "BULLET_HL_SIZE must be 1024 or 1536");

    let total_sb = env_usize("BULLET_TOTAL_SB", 2500);
    let start_sb = env_usize("BULLET_START_SB", 1);
    let end_sb = env_usize("BULLET_END_SB", total_sb).min(total_sb);
    let batches_per_superbatch = env_usize("BULLET_BATCHES_PER_SB", 610);
    let save_rate = env_usize("BULLET_SAVE_RATE", 200);
    let net_id = env::var("BULLET_NET_ID").unwrap_or_else(|_| "nnue_v5_big".to_string());
    let output_dir = env::var("BULLET_OUTPUT_DIR").unwrap_or_else(|_| "checkpoints_big".to_string());
    let resume_from = env::var("BULLET_RESUME_DIR").ok().filter(|s| !s.is_empty());

    let initial_lr = env_f32("BULLET_LR_INIT", 0.001);
    let final_lr = env_f32("BULLET_LR_FINAL", 0.00001);
    let wdl_start = env_f32("BULLET_WDL_START", 0.25);
    let wdl_end = env_f32("BULLET_WDL_END", 0.55);
    let ft_decay = env_f32("BULLET_FT_DECAY", 0.012);

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w")
                .transform(|store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(NUM_INPUT_BUCKETS);
                    weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                })
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w"),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w"),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w"),
            SavedFormat::id("l3b"),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0f = builder.new_weights("l0f", Shape::new(hl_size, 768), InitSettings::Zeroed);
            let mut l0 = builder.new_affine("l0", 768 * NUM_INPUT_BUCKETS, hl_size);
            l0.init_with_effective_input_size(32);
            l0.weights = l0.weights + l0f.repeat(NUM_INPUT_BUCKETS);

            let l1 = builder.new_affine("l1", hl_size, NUM_OUTPUT_BUCKETS * L2_SIZE);
            let l2 = builder.new_affine("l2", L2_SIZE, NUM_OUTPUT_BUCKETS * L3_SIZE);
            let l3 = builder.new_affine("l3", L3_SIZE, NUM_OUTPUT_BUCKETS);

            let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
            let stm_hidden = ft(stm_inputs, 0, hl_size / 2) * ft(stm_inputs, hl_size / 2, hl_size);
            let ntm_hidden = ft(ntm_inputs, 0, hl_size / 2) * ft(ntm_inputs, hl_size / 2, hl_size);

            let hl1 = stm_hidden.concat(ntm_hidden);
            let l1_out = l1.forward(hl1).select(output_buckets);
            let skip = l1_out.slice_rows(0, 1);
            let hl2 = l1_out.screlu();
            let hl3 = l2.forward(hl2).select(output_buckets).screlu();
            l3.forward(hl3).select(output_buckets) + skip
        });

    let ft_clip = AdamWParams { decay: ft_decay, max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    let head_clip = AdamWParams { max_weight: 1.98, min_weight: -1.98, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", ft_clip);
    trainer.optimiser.set_params_for_weight("l0f", ft_clip);
    trainer.optimiser.set_params_for_weight("l1w", head_clip);
    trainer.optimiser.set_params_for_weight("l2w", head_clip);
    trainer.optimiser.set_params_for_weight("l3w", head_clip);

    if let Some(ref ckpt) = resume_from {
        println!("Resuming bullet NNUEV5 Big trainer from checkpoint: {ckpt}");
        trainer.load_from_checkpoint(ckpt);
    }

    let schedule = TrainingSchedule {
        net_id,
        eval_scale: 400.0,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch,
            start_superbatch: start_sb,
            end_superbatch: end_sb,
        },
        wdl_scheduler: wdl::LinearWDL { start: wdl_start, end: wdl_end },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr,
            final_lr,
            final_superbatch: total_sb,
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

    println!(
        "Running NNUEV5 Big (32 KB, HL={hl_size}): SB {start_sb}..={end_sb}/{total_sb}, lr={initial_lr}->{final_lr}, wdl={wdl_start}->{wdl_end}"
    );
    trainer.run(&schedule, &settings, &dataloader);
}
