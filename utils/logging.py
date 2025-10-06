from loguru import logger
import os


class GetLogging:
    """
    日志配置
    """
    _instance = None

    def __init__(self, path):
        # 错误日志
        logger.add(
            os.path.join("logs/ERROR", path + "_{time:YYYY-MM-DD}.log"),
            format="{time:YYYY-MM-DD at HH:mm:ss} | {level} | {message}",
            filter=lambda x: True if x["level"].name == "ERROR" else False,
            rotation="00:00", retention=7, level='ERROR', encoding='utf-8'
        )
        # 警告日志
        logger.add(
            os.path.join("logs/WARNING", path + "_{time:YYYY-MM-DD}.log"),
            format="{time:YYYY-MM-DD at HH:mm:ss} | {level} | {message}",
            filter=lambda x: True if x["level"].name == "WARNING" else False,
            rotation="00:00", retention=7, level='WARNING', encoding='utf-8',
        )
        # 普通记录日志
        logger.add(
            os.path.join("logs/INFO", path + "_{time:YYYY-MM-DD}.log"),
            format="{time:YYYY-MM-DD at HH:mm:ss} | {level} | {message}",
            filter=lambda x: True if x["level"].name == "INFO" else False,
            rotation="00:00", retention=7, level='INFO', encoding='utf-8',
        )

        # debug日志
        logger.add(
            os.path.join("logs/DEBUG", path + "_{time:YYYY-MM-DD}.log"),
            format="{time:YYYY-MM-DD at HH:mm:ss} | {level} | {message}",
            rotation="00:00", retention=7, level='DEBUG', encoding='utf-8'
        )

        self.logger = logger

    @classmethod
    def get_logger(cls, path):
        return cls(path).logger


