"""Small shared helpers: timestamped logging / file saving and byte formatting."""

import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


class Log:
    def __init__(self, msg=None, filename='', output='screen'):
        self.filename = filename
        self.output_file = output in ('file', 'both')
        self.output_screen = output in ('screen', 'both')
        self.start_time = time.time()

        if msg:
            self._output(msg)

    def stop(self, msg=None):
        m, s = divmod(time.time() - self.start_time, 60)
        h, m = divmod(m, 60)

        if msg:
            self._output(msg)

        self._output('Total time: {:d}:{:02d}:{:02d}.{:04d}'.format(
            int(h), int(m), int(s), int((s - int(s)) * 10000)
        ))

    def log(self, msg):
        self._output(msg)

    def _output(self, msg):
        output = '{:} - {:}'.format(
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            msg
        )

        if self.output_file:
            with open(self.filename, "a", encoding="utf-8") as f:
                f.write(output + '\n')

        if self.output_screen:
            print(output)

    @staticmethod
    @contextmanager
    def save_file(path, timestamp="%Y%m%d%H%M"):
        """Yield a timestamped variant of *path* and report the saved size afterwards.

        with Log.save_file("output/chunks.csv") as filename:
            df.to_csv(filename, index=False)   # -> output/chunks_202611260954.csv
        """
        path = Path(path)
        filename = path.with_name(
            f"{path.stem}_{datetime.now():{timestamp}}{path.suffix}"
        )
        filename.parent.mkdir(parents=True, exist_ok=True)

        yield filename

        if filename.exists():
            print(
                "File saved to `{:}` ({:})".format(
                    filename,
                    Formatter.byte_number_format(filename.stat().st_size)
                )
            )


class Formatter:
    @staticmethod
    def byte_number_format(num, suffix='B'):
        for unit in ['', 'K', 'M', 'G', 'T', 'P', 'E', 'Z']:
            if abs(num) < 1024.0:
                return "%3.1f%s%s" % (num, unit, suffix)
            num /= 1024.0

        return "%.1f%s%s" % (num, 'Y', suffix)
