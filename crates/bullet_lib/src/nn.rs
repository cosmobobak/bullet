pub use bullet_compiler::model::{Affine, InitSettings, ModelBuilder, ModelNode, Shape};

#[cfg(all(feature = "metal", any(feature = "cuda", feature = "rocm")))]
compile_error!("The 'metal' feature cannot be enabled at the same time as 'cuda' or 'rocm'. Choose one GPU backend.");

#[cfg(feature = "cuda")]
pub type ExecutionContext = bullet_gpu::runtime::cuda::Cuda;

#[cfg(all(feature = "rocm", not(feature = "cuda")))]
pub type ExecutionContext = bullet_gpu::runtime::rocm::ROCm;

#[cfg(all(feature = "metal", not(any(feature = "cuda", feature = "rocm"))))]
pub type ExecutionContext = bullet_gpu::runtime::metal::Metal;

#[cfg(not(any(feature = "cuda", feature = "rocm", feature = "metal")))]
pub type ExecutionContext = bullet_gpu::runtime::mock::MockGpu;

pub mod optimiser {
    use super::ExecutionContext;

    use bullet_trainer::optimiser::{self, OptimiserState, radam};

    pub type AdamWOptimiser = optimiser::adam::AdamW<ExecutionContext>;
    pub type RAdamOptimiser = radam::RAdam<ExecutionContext>;
    pub type RangerOptimiser = optimiser::ranger::Ranger<ExecutionContext>;
    pub type LookaheadAdamWOptimiser = optimiser::ranger::LookaheadAdamW<ExecutionContext>;
    pub type MuonOptimiser = optimiser::muon::Muon<ExecutionContext>;
    pub type LookaheadMuonOptimiser = optimiser::ranger::LookaheadMuon<ExecutionContext>;
    pub use optimiser::{
        Optimiser,
        adam::AdamWParams,
        muon::{MuonMatrixParams, MuonParams},
        ranger::{RangerLookaheadParams, RangerParams},
    };

    pub trait OptimiserType: Default {
        type Optimiser: OptimiserState<ExecutionContext>;
    }

    #[derive(Default)]
    pub struct AdamW;
    impl OptimiserType for AdamW {
        type Optimiser = AdamWOptimiser;
    }

    #[derive(Default)]
    pub struct RAdam;
    impl OptimiserType for RAdam {
        type Optimiser = RAdamOptimiser;
    }

    #[derive(Default)]
    pub struct Ranger;
    impl OptimiserType for Ranger {
        type Optimiser = RangerOptimiser;
    }

    #[derive(Default)]
    pub struct LookaheadAdamW;
    impl OptimiserType for LookaheadAdamW {
        type Optimiser = LookaheadAdamWOptimiser;
    }

    /// Muon (with auxiliary AdamW for non-matrix / excluded weights).
    ///
    /// ```ignore
    /// use bullet_lib::nn::optimiser::MuonParams;
    /// let exclude = MuonParams { use_muon: false, ..Default::default() };
    /// trainer.optimiser.set_params_for_weight("l0w", exclude);
    /// ```
    #[derive(Default)]
    pub struct Muon;
    impl OptimiserType for Muon {
        type Optimiser = MuonOptimiser;
    }

    #[derive(Default)]
    pub struct LookaheadMuon;
    impl OptimiserType for LookaheadMuon {
        type Optimiser = LookaheadMuonOptimiser;
    }

    #[derive(Clone, Copy, Debug)]
    pub struct RAdamParams {
        pub decay: f32,
        pub beta1: f32,
        pub beta2: f32,
        pub min_weight: f32,
        pub max_weight: f32,
        pub lr_scale: f32,
    }

    impl From<RAdamParams> for radam::RAdamParams {
        fn from(value: RAdamParams) -> Self {
            radam::RAdamParams {
                beta1: value.beta1,
                beta2: value.beta2,
                n_sma_threshold: 5.0,
                decay: value.decay,
                clip: Some((value.min_weight, value.max_weight)),
                lr_scale: value.lr_scale,
            }
        }
    }
}
