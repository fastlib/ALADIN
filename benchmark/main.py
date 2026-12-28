import argparse

from train import Trainer


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dump-folder', type=str, required=True)
    parser.add_argument('--corrections', type=str)
    args = parser.parse_args()

    trainer = Trainer(dump_folder=args.dump_folder, corrections=args.corrections)
    trainer.run_training()
    #trainer.only_validation()
