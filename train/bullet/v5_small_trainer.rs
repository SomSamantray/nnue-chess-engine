// jw1912/bullet CUDA trainer for NNUEV5 Dual-Net Small Network:
//   (768 x 16 Horizontal-Mirrored King Buckets -> 128) x 2
//   -> Pairwise CReLU (64 pairs/perspective = 128) -> 8 Output Buckets
//   with Virtual 768-feature Input Factoriser (l0f) folded into l0w on save.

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

const HL_SIZE: usize = 128;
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

fn env_usize(key: &str, default: usize) -> usize {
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

    let total_sb = env_usize("BULLET_TOTAL_SB", 200);
    let start_sb = env_usize("BULLET_START_SB", 1);
    let end_sb = env_usize("BULLET_END_SB", total_sb).min(total_sb);
    let batches_per_superbatch = env_usize("BULLET_BATCHES_PER_SB", 610);
    let save_rate = env_usize("BULLET_SAVE_RATE", 50);
    let net_id = env::var("BULLET_NET_ID").unwrap_or_else(|_| "nnue_v5_small".to_string());
    let output_dir = env::var("BULLET_OUTPUT_DIR").unwrap_or_else(|_| "checkpoints_small".to_string());
    let resume_from = env::var("BULLET_RESUME_DIR").ok().filter(|s| !s.is_empty());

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
            SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
            SavedFormat::id("l1b").round().quantise::<i32>(i32::from(QA) * i32::from(QB)),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0f = builder.new_weights("l0f", Shape::new(HL_SIZE, 768), InitSettings::Zeroed);
            let mut l0 = builder.new_affine("l0", 768 * NUM_INPUT_BUCKETS, HL_SIZE);
            l0.init_with_effective_input_size(32);
            l0.weights = l0.weights + l0f.repeat(NUM_INPUT_BUCKETS);

            let l1 = builder.new_affine("l1", HL_SIZE, NUM_OUTPUT_BUCKETS);
            let stm_pw = l0.forward(stm_inputs).crelu().pairwise_mul();
            let ntm_pw = l0.forward(ntm_inputs).crelu().pairwise_mul();
            l1.forward(stm_pw.concat(ntm_pw)).select(output_buckets)
        });

    let ft_clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    let out_clip = AdamWParams { max_weight: 1.98, min_weight: -1.98, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", ft_clip);
    trainer.optimiser.set_params_for_weight("l0f", ft_clip);
    trainer.optimiser.set_params_for_weight("l1w", out_clip);

    if let Some(ref ckpt) = resume_from {
        println!("Resuming bullet NNUEV5 Small trainer from checkpoint: {ckpt}");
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
        wdl_scheduler: wdl::LinearWDL { start: 0.25, end: 0.50 },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr: 0.001,
            final_lr: 0.00001,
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

    println!("Running NNUEV5 Small (HL={HL_SIZE}) trainer: SB {start_sb}..={end_sb}/{total_sb}");
    trainer.run(&schedule, &settings, &dataloader);
}
