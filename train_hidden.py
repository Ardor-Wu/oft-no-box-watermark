import argparse
import logging
import os
import pickle
import pprint
import sys

import torch

from train import train
from noise_argparser import NoiseArgParser
from noise_layers.noiser import Noiser
from model.hidden import Hidden
from options import *
import utils


def main():
    # 1) Create a separate parser for common arguments.
    common_parser = argparse.ArgumentParser(add_help=False)
    common_parser.add_argument('--data-dir', '-d', type=str, default='data',
                               help='Directory where the data is stored.')
    common_parser.add_argument('--epochs', '-e', type=int, default=300,
                               help='Number of epochs to run the simulation.')
    common_parser.add_argument('--seed', default=42, type=int,
                               help='Random seed.')
    common_parser.add_argument('--gpu', default=0, type=int,
                               help='GPU device id to use.')
    common_parser.add_argument('--model_type', default='cnn', type=str,
                               help='Model architecture type (e.g. "cnn" or "resnet").')
    common_parser.add_argument('--dataset', default='DB', type=str,
                               help='Dataset to use (e.g. "DB").')
    common_parser.add_argument('--overlap', default=0, type=float,
                               help='Overlap value for the dataset (e.g. 0).')

    # --mbrs when using mbrs noise
    common_parser.add_argument('--mbrs', action='store_true',
                               help='Use MBRS noise layers.') \
        # --per_image_noise when using per-image noise
    common_parser.add_argument('--per_image_noise', action='store_true',
                               help='Use per-image sampled random noise layers. only when not using mbrs noise.')

    # 2) Main parser with description
    parent_parser = argparse.ArgumentParser(
        description='Training of HiDDeN nets'
    )

    subparsers = parent_parser.add_subparsers(dest='command', help='Sub-parser for commands')

    # 3) NEW run parser
    new_run_parser = subparsers.add_parser(
        'new',
        parents=[common_parser],
        help='Start a new run',
        add_help=True
    )
    new_run_parser.add_argument('--batch-size', '-b', required=True, type=int,
                                help='Batch size.')
    new_run_parser.add_argument('--name', required=True, type=str,
                                help='Experiment name.')
    new_run_parser.add_argument('--size', '-s', default=128, type=int,
                                help='Image size (square dimensions).')
    new_run_parser.add_argument('--message', '-m', default=30, type=int,
                                help='Length in bits of the watermark.')
    new_run_parser.add_argument('--continue-from-folder', '-c', default='', type=str,
                                help='Folder from which to continue a previous run.')
    new_run_parser.add_argument('--tensorboard', action='store_true',
                                help='Use to switch on Tensorboard logging.')
    new_run_parser.add_argument('--enable-fp16', dest='enable_fp16', action='store_true',
                                help='Enable mixed-precision training.')
    new_run_parser.add_argument('--noise', nargs='*', action=NoiseArgParser,
                                help=("Noise layers configuration. Use quotes when specifying configuration, "
                                      "e.g. 'cropout((0.55, 0.6), (0.55, 0.6))'"))
    new_run_parser.add_argument('--encoder_loss', default=0.7, type=float)
    new_run_parser.add_argument('--decoder_loss', default=1.0, type=float)

    # Provide defaults for flags not set via command line
    new_run_parser.set_defaults(tensorboard=False)
    new_run_parser.set_defaults(enable_fp16=False)

    # 4) CONTINUE run parser
    continue_parser = subparsers.add_parser(
        'continue',
        parents=[common_parser],
        help='Continue a previous run',
        add_help=True
    )
    continue_parser.add_argument('--folder', '-f', required=True, type=str,
                                 help='Folder of the run to continue from.')
    continue_parser.add_argument('--start-from-epoch', type=int, default=None,
                                 help='Specify which epoch checkpoint to load. '
                                      'If omitted, the last checkpoint is used.')

    # Parse command line
    args = parent_parser.parse_args()

    # Setup seed and device
    utils.setup_seed(args.seed)
    device = torch.device('cuda:' + str(args.gpu)) if torch.cuda.is_available() else torch.device('cpu')

    # Containers for model/training config
    checkpoint = None
    loaded_checkpoint_file_name = None

    # --- Command: CONTINUE ---
    if args.command == 'continue':
        old_run_folder = args.folder  # The original folder
        options_file = os.path.join(old_run_folder, 'options-and-config.pickle')

        train_options, hidden_config, noise_config = utils.load_options(options_file)

        # Decide which checkpoint to load
        if args.start_from_epoch is not None:
            checkpoint_path = os.path.join(
                old_run_folder, 'checkpoints', f'epoch-{args.start_from_epoch}.pth'
            )
            if not os.path.isfile(checkpoint_path):
                print(f"Checkpoint for epoch {args.start_from_epoch} not found at: {checkpoint_path}")
                sys.exit(1)

            print(f"Loading checkpoint from epoch {args.start_from_epoch}")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            loaded_checkpoint_file_name = checkpoint_path
            train_options.start_epoch = args.start_from_epoch + 1
        else:
            # Load the last checkpoint by default
            checkpoint, loaded_checkpoint_file_name = utils.load_last_checkpoint(
                os.path.join(old_run_folder, 'checkpoints')
            )
            train_options.start_epoch = checkpoint['epoch'] + 1

        # If user overrode data-dir
        if args.data_dir != 'data':  # user-supplied a custom dir
            train_options.train_folder = os.path.join(args.data_dir, 'train')
            train_options.validation_folder = os.path.join(args.data_dir, 'val')

        # If user overrode epochs
        if args.epochs is not None:
            if train_options.start_epoch < args.epochs:
                train_options.number_of_epochs = args.epochs
            else:
                print(f'Command-line specifies epochs = {args.epochs}, but folder={args.folder} '
                      f'already contains checkpoint for epoch = {train_options.start_epoch}.')
                sys.exit(1)

        # NEW logging/checkpoint folder for continuing
        # e.g., old_run_folder = "./runs/my_run", we create: "./runs/my_run_CONT_seed42"
        this_run_folder = f"{old_run_folder}_CONT_seed{args.seed}"
        os.makedirs(this_run_folder, exist_ok=True)

    # --- Command: NEW ---
    else:
        start_epoch = 1
        train_options = TrainingOptions(
            batch_size=args.batch_size,
            number_of_epochs=args.epochs,
            train_folder=os.path.join(args.data_dir, 'train'),
            validation_folder=os.path.join(args.data_dir, 'val'),
            runs_folder=os.path.join('.', 'runs'),
            start_epoch=start_epoch,
            experiment_name=args.name
        )

        noise_config = args.noise if args.noise is not None else []
        encoder_blocks = 4 if args.model_type == 'cnn' else 7

        hidden_config = HiDDenConfiguration(
            H=args.size,
            W=args.size,
            message_length=args.message,
            encoder_blocks=encoder_blocks,
            encoder_channels=64,
            decoder_blocks=7,
            decoder_channels=64,
            use_discriminator=True,
            use_vgg=False,
            discriminator_blocks=3,
            discriminator_channels=64,
            decoder_loss=args.decoder_loss,
            encoder_loss=args.encoder_loss,
            adversarial_loss=1e-3,
            enable_fp16=args.enable_fp16
        )

        # Create a fresh folder for this new run
        this_run_folder = utils.create_folder_for_run(
            train_options.runs_folder,
            args.name
        )
        # Save config
        with open(os.path.join(this_run_folder, 'options-and-config.pickle'), 'wb+') as f:
            pickle.dump(train_options, f)
            pickle.dump(noise_config, f)
            pickle.dump(hidden_config, f)

    # --- Set up logging in the chosen folder ---
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[
            logging.FileHandler(os.path.join(this_run_folder, f'{train_options.experiment_name}.log')),
            logging.StreamHandler(sys.stdout)
        ]
    )

    # Optionally set up tensorboard
    if (
            (args.command == 'new' and args.tensorboard) or
            (args.command == 'continue' and os.path.isdir(os.path.join(this_run_folder, 'tb-logs')))
    ):
        logging.info('Tensorboard is enabled. Creating logger.')
        from tensorboard_logger import TensorBoardLogger
        tb_logger = TensorBoardLogger(os.path.join(this_run_folder, 'tb-logs'))
    else:
        tb_logger = None

    # Prepare noise layers and model
    noiser = Noiser(noise_config, device)
    model = Hidden(hidden_config, device, noiser, model_type=args.model_type)

    # If continuing, load the model from the old checkpoint
    if args.command == 'continue':
        logging.info(f'Loading checkpoint from file {loaded_checkpoint_file_name}')
        utils.model_from_checkpoint(model, checkpoint)

    # Print out model/config info
    logging.info('HiDDeN model: {}\n'.format(model.to_stirng()))
    logging.info('Model Configuration:\n')
    logging.info(pprint.pformat(vars(hidden_config)))
    logging.info('\nNoise configuration:\n')
    logging.info(pprint.pformat(str(noise_config)))
    logging.info('\nTraining options:\n')
    logging.info(pprint.pformat(vars(train_options)))

    # Start training
    train(model, device, hidden_config, train_options, this_run_folder, tb_logger, dataset=args.dataset,
          overlap=args.overlap, mbrs=args.mbrs, per_image_noise=args.per_image_noise)


if __name__ == '__main__':
    main()
