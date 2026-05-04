import os
import argparse

import torch  # pyright: ignore[reportMissingImports]

from model.hidden import Hidden
from noise_layers.noiser import Noiser
from options import TrainingOptions, HiDDenConfiguration
import utils
from attack_func import test_tfattk_hidden


# from targets.MBRS.MBRS import MBRS
# from targets.stegastamp.stega_stamp import StegaStampModel
# from targets.RivaGAN_inference.RivaGAN_inference import RivaGAN

# TrustMark adapter — imported lazily to avoid torchvision::nms conflicts when
# the trustmark package is not installed in the active environment.
def _load_trustmark_adapter(device):
    """Load TrustMark adapter, importing torchvision first to avoid nms schema conflicts."""
    try:
        import torchvision  # noqa: F401 — must be imported before trustmark
    except ImportError:
        pass
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'trustmark_adapter',
        os.path.join(os.path.dirname(__file__), 'targets', 'trustmark.py')
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TrustMark(device=device)


def get_dir(arch, length, dataset):
    train_type = arch + str(length)
    train_type += 'db' if dataset == 'DB' else 'mj'
    return train_type


def resolve_checkpoint_path(explicit_path, method, arch, length, dataset, model_index):
    if explicit_path:
        return explicit_path
    dir_name = get_dir(arch, length, dataset)
    return f'models/{method}/{dir_name}/model_{model_index}.pth'


def main():
    """
    Main function to perform the transfer attack.
    """
    default_results_tag = '30bits_AT_DALLE_200epochs_50maintrain'

    # Argument parsing
    parser = argparse.ArgumentParser(description='Transfer Attack')
    parser.add_argument('--num_models', type=int, default=50, help='Number of surrogate models')

    parser.add_argument('--device', type=int, default=0, help='CUDA device ID to use')
    parser.add_argument('--no_optimization', action='store_true', help='Disable optimization')
    parser.add_argument('--normalized', action='store_true', help='Normalize the watermark')
    parser.add_argument('--PA', type=str, default='mean', help='Parameter aggregation method for non-optimization')

    parser.add_argument('--normalization', type=str, default='clamp', help='Normalization method')
    parser.add_argument('--model_index', type=int, default=1, help='Model index when num_models=1')
    parser.add_argument('--vic_model_index', type=int, default=1, help='Victim model index when num_models=1')
    parser.add_argument('--data_name', type=str, default='DB', help='Data name for the model')
    parser.add_argument('--r', type=float, default=0.25, help="L-infinity norm used in the attack")
    parser.add_argument('--diffpure', type=float, default=0, help="diffpure strength")

    # no use for now
    parser.add_argument('--resnet_same_encoder', action='store_true', help='Use same encoder blocks for resnet')
    parser.add_argument('--visualization', action='store_true',
                        help='if true, only attack first batch and do not load cache for Hu et al., for time measurement')
    parser.add_argument('--no_cache', action='store_true',
                        help='if true, do not load cache for Hu et al., for time measurement')
    # parser.add_argument('--train_type', type=str, default='AT',
    #                    help='AT checkpoints share a common naming convention across evaluation methods')

    # for target

    parser.add_argument('--vic_len', type=int, default=30, help='Target message length; defaults based on target')
    parser.add_argument('--vic_arch', type=str, default='cnn', choices=['cnn', 'resnet'],
                        help='Surrogate architecture')
    parser.add_argument('--vic_method', type=str, default='hidden', help='Surrogate method')
    parser.add_argument('--vic_dataset', type=str, choices=['DB', 'midjourney'], default='DB',
                        help='Surrogate dataset (DB or Midjourney)')
    parser.add_argument('--eval_dataset', type=str, choices=['DB', 'midjourney', 'nlb'], default=None,
                        help='Evaluation image source override, independent from victim checkpoint dataset')
    parser.add_argument('--eval_manifest', type=str, default=None,
                        help='Explicit DB evaluation manifest override (.jsonl); when set, replaces --val_dataset')

    parser.add_argument('--sur_len', type=int, default=30, help='Surrogate message length')
    parser.add_argument('--sur_arch', type=str, default='cnn', choices=['cnn', 'resnet'], help='Surrogate architecture')
    parser.add_argument('--sur_method', type=str, default='hidden', help='Surrogate method')
    parser.add_argument('--sur_dataset', type=str, choices=['DB', 'midjourney'], default='DB',
                        help='Surrogate dataset (DB or Midjourney)')
    parser.add_argument('--sur_checkpoint', type=str, default=None,
                        help='Explicit surrogate checkpoint path override')
    parser.add_argument('--vic_checkpoint', type=str, default=None,
                        help='Explicit victim checkpoint path override')
    parser.add_argument('--message_mode', type=str, default='flip', choices=['flip', 'random', 'zeros', 'ones'],
                        help='OFT message mode')
    parser.add_argument('--size', type=int, default=128, help='Image size used by the OFT path')
    parser.add_argument('--batch_size', type=int, default=100, help='Batch size used by the OFT path')
    parser.add_argument('--val_dataset', type=str, default='large_random_1k',
                        help='Validation dataset name or manifest .jsonl path for DB evaluation')
    parser.add_argument('--fixed_message', action='store_true',
                        help='Use a deterministic fixed message instead of random message bits')
    parser.add_argument('--message_seed', type=int, default=42,
                        help='Seed for deterministic message generation / stochastic components')
    parser.add_argument('--results_tag', '--result_tag', dest='results_tag', type=str, default=None,
                        help='Optional experiment/result tag used for training outputs and result directories')

    args = parser.parse_args()

    # Set device
    device = torch.device(f'cuda:{args.device}') if torch.cuda.is_available() else torch.device('cpu')

    # General parameters
    data_dir = ''
    batch_size = args.batch_size
    epochs = 200
    num_models = args.num_models
    name = args.results_tag or default_results_tag
    size = args.size
    val_dataset = args.val_dataset
    if args.eval_manifest:
        val_dataset = args.eval_manifest
    eval_dataset = args.eval_dataset or ('DB' if args.eval_manifest else args.vic_dataset)
    if args.eval_manifest and eval_dataset != 'DB':
        raise ValueError('--eval_manifest is only supported with DB evaluation; set --eval_dataset DB or omit it')
    enable_fp16 = True
    noise = None

    # data_name = args.data_name
    # wm_method = args.sur_method  # 'hidden'
    # model_type = args.model_type  # victim model type
    white = False
    smooth = False

    if args.sur_checkpoint or args.vic_checkpoint:
        if not args.sur_checkpoint or not args.vic_checkpoint:
            raise ValueError('sur_checkpoint and vic_checkpoint must be provided together')
        if num_models != 1:
            raise ValueError('explicit checkpoint overrides currently support num_models=1 only')

    # Determine target message length if not specified
    vic_len = args.vic_len
    if vic_len == -1:
        vic_lens = {'hidden': 30, 'mbrs': 64, 'stega': 100, 'RivaGAN': 32}
        vic_len = vic_lens.get(args.target, 30)

    fixed_message = args.fixed_message
    PA = args.PA
    optimization = not args.no_optimization

    utils.setup_seed(args.message_seed)

    if args.normalized:
        assert not optimization, "Normalization requires optimization to be disabled"
        budget = args.r
    else:
        budget = None

    start_epoch = 1
    train_options = TrainingOptions(
        batch_size=batch_size,
        number_of_epochs=epochs,
        train_folder=os.path.join(data_dir, 'train'),
        validation_folder=os.path.join(data_dir, 'val'),
        runs_folder=os.path.join('.', 'runs'),
        start_epoch=start_epoch,
        experiment_name=name
    )

    # Configure noise
    noise_config = noise if noise is not None else []
    noiser = Noiser(noise_config, device)

    encoder_blocks = 4 if (args.sur_arch == 'cnn') else 7
    sur_config = HiDDenConfiguration(
        H=size, W=size,
        message_length=args.sur_len,
        encoder_blocks=encoder_blocks,
        encoder_channels=64,
        decoder_blocks=7, decoder_channels=64,
        use_discriminator=True,
        use_vgg=False,
        discriminator_blocks=3, discriminator_channels=64,
        decoder_loss=1.0,
        encoder_loss=0.7,
        adversarial_loss=1e-3,
        enable_fp16=enable_fp16
    )

    # Target model configuration
    if args.vic_method == 'trustmark':
        model = _load_trustmark_adapter(device)
        vic_len = model.payload_length
        target_config = HiDDenConfiguration(
            H=size, W=size,
            message_length=vic_len,
            encoder_blocks=4,
            encoder_channels=64,
            decoder_blocks=7, decoder_channels=64,
            use_discriminator=True,
            use_vgg=False,
            discriminator_blocks=3, discriminator_channels=64,
            decoder_loss=1.0,
            encoder_loss=0.7,
            adversarial_loss=1e-3,
            enable_fp16=enable_fp16
        )
    elif args.vic_method in ['hidden', 'mbrs', 'stega', 'RivaGAN']:
        encoder_blocks = 4 if (args.vic_arch == 'cnn' or args.resnet_same_encoder) else 7
        target_config = HiDDenConfiguration(
            H=size, W=size,
            message_length=vic_len,
            encoder_blocks=encoder_blocks,
            encoder_channels=64,
            decoder_blocks=7, decoder_channels=64,
            use_discriminator=True,
            use_vgg=False,
            discriminator_blocks=3, discriminator_channels=64,
            decoder_loss=1.0,
            encoder_loss=0.7,
            adversarial_loss=1e-3,
            enable_fp16=enable_fp16
        )
        model = Hidden(target_config, device, noiser, args.vic_arch)
    else:
        raise ValueError(f"Unknown target model: {args.vic_method}")

    '''
    elif target == 'mbrs':
        if target_length == 64:
            model = MBRS(H=size, W=size, message_length=target_length, device=device)
        else:
            model = MBRS(H=256, W=256, message_length=target_length, device=device)
    elif target == 'stega':
        model_path = 'targets/checkpoints/stegaStamp/stegastamp_pretrained'
        model = StegaStampModel(model_path, device=device)
    elif target == 'RivaGAN':
        model = RivaGAN(device=device)
    else:
        raise ValueError(f"Unknown target model: {target}")
    '''
    '''
    # Load the target model checkpoint if necessary
    if target == 'hidden':
        if 'DB' in data_name:
            target_cp_file = (
                f'target_model/'
                f'{target_length}bits_{model_type}_AT.pth'
            )
        elif 'midjourney' in data_name:
            target_cp_file = (
                f'target_model/'
                f'{target_length}bits_{model_type}_AT_midjourney.pth'
            )
        else:
            raise ValueError(f"Unknown data_name: {data_name}")

        if args.resnet_same_encoder:
            target_cp_file = target_cp_file.replace('.pth', '_resnet_same_encoder.pth')

    '''

    vic_dir = get_dir(args.vic_arch, vic_len, args.vic_dataset)
    sur_dir = get_dir(args.sur_arch, args.sur_len, args.sur_dataset)
    vic_cp_file = 'trustmark://adapter'

    if args.vic_method != 'trustmark':
        vic_cp_file = resolve_checkpoint_path(
            args.vic_checkpoint,
            args.vic_method,
            args.vic_arch,
            vic_len,
            args.vic_dataset,
            args.vic_model_index,
        )
        vic_checkpoint = torch.load(vic_cp_file, map_location='cpu')
        utils.model_from_checkpoint(model, vic_checkpoint)

    # Set up surrogate models
    sur_cp_list = []

    # Determine model indices
    if num_models == 1:
        indices = [args.model_index]
    else:
        indices = list(range(1, num_models + 1))

    for idx in indices:
        checkpoint_path = resolve_checkpoint_path(
            args.sur_checkpoint,
            args.sur_method,
            args.sur_arch,
            args.sur_len,
            args.sur_dataset,
            idx,
        )
        sur_cp_list.append(checkpoint_path)

    sur_model_list = []
    for idx, sur_cp_path in enumerate(sur_cp_list):
        if args.sur_method == 'trustmark':
            surrogate_model = _load_trustmark_adapter(device)
            sur_model_list.append(surrogate_model)
        elif args.sur_method in ['hidden', 'mbrs']:
            surrogate_model = Hidden(sur_config, device, noiser, args.sur_arch)
            if white:
                linear_layer = torch.nn.Linear(30, 30, bias=True)
                surrogate_model.decoder = torch.nn.Sequential(  # pyright: ignore[reportAttributeAccessIssue]
                    surrogate_model.decoder, linear_layer.to(device)
                )
                checkpoint = torch.load(sur_cp_path.replace(".pth", "_whit.pth"), map_location='cpu')
            else:
                checkpoint = torch.load(sur_cp_path, map_location='cpu')
            utils.model_from_checkpoint(surrogate_model, checkpoint)
            sur_model_list.append(surrogate_model)
        else:
            raise NotImplementedError(f"Surrogate model for wm_method '{args.sur_method}' is not implemented")

    # Run the transfer attack
    source_model = f'model_{args.model_index}'
    target_model = f'model_{args.vic_model_index}'
    direction = f'{args.sur_method}/{args.sur_arch}/{args.sur_len}->{args.vic_method}/{args.vic_arch}/{vic_len}'

    if args.vic_method == 'trustmark':
        vic_checkpoint_identity = 'trustmark://adapter'
    else:
        vic_checkpoint_identity = vic_cp_file

    if args.sur_method == 'trustmark':
        sur_checkpoint_identity = 'trustmark://adapter'
    elif args.sur_checkpoint:
        sur_checkpoint_identity = args.sur_checkpoint
    elif len(sur_cp_list) == 1:
        sur_checkpoint_identity = sur_cp_list[0]
    else:
        sur_checkpoint_identity = '|'.join(sur_cp_list)

    sur_identity = f'{args.sur_method}/{args.sur_arch}/{args.sur_len}/{sur_checkpoint_identity}'
    vic_identity = f'{args.vic_method}/{args.vic_arch}/{vic_len}/{vic_checkpoint_identity}'

    message_policy = (
        f'shared_30bit_lineage_prefix_{vic_len}' if fixed_message else 'random_per_batch'
    )

    metric_metadata = {
        'size': size,
        'source_model': source_model,
        'target_model': target_model,
        'direction': direction,
        'message_seed': args.message_seed,
        'eval_dataset': eval_dataset,
        'sur_method': args.sur_method,
        'sur_arch': args.sur_arch,
        'sur_len': args.sur_len,
        'sur_checkpoint': sur_checkpoint_identity,
        'sur_identity': sur_identity,
        'vic_method': args.vic_method,
        'vic_arch': args.vic_arch,
        'vic_len': vic_len,
        'vic_checkpoint': vic_checkpoint_identity,
        'vic_identity': vic_identity,
        'message_policy': message_policy,
        'message_lineage_bits': 30 if fixed_message else '',
        'message_effective_bits': vic_len if fixed_message else '',
    }

    test_tfattk_hidden(
        model=model,
        model_list=sur_model_list,
        device=device,
        hidden_config=target_config,
        train_options=train_options,
        val_dataset=val_dataset,
        train_type=args.sur_method + sur_dir + '_Attacks_' + args.vic_method + vic_dir,
        model_type=args.vic_arch,
        data_name=eval_dataset,
        checkpoint_data_name=args.vic_dataset,
        wm_method=args.sur_method,
        target=args.vic_method,
        smooth=smooth,
        target_length=args.vic_len,
        num_models=num_models,
        fixed_message=fixed_message,
        optimization=optimization,
        PA=PA,
        budget=budget,
        resnet_same_encoder=args.resnet_same_encoder,
        normalization=args.normalization,
        r=args.r,
        model_index=args.model_index,
        diffpure=args.diffpure,
        visualization=args.visualization,
        no_cache=True,
        message_mode=args.message_mode,
        size=size,
        result_tag=args.results_tag,
        vic_model_index=args.vic_model_index,
        source_model=source_model,
        target_model=target_model,
        direction=direction,
        message_seed=args.message_seed,
        eval_manifest=args.eval_manifest,
        metric_metadata=metric_metadata,
        # True,  # avoid loading cache
    )


if __name__ == '__main__':
    main()
