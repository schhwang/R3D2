import tyro

from r3d2.conf.config import ConfigList, ConfigType


def main(cfg: ConfigType) -> None:
    model, data, trainer = cfg.instantiate()
    trainer.validation(model, data)


if __name__ == "__main__":
    main(tyro.cli(ConfigList))
