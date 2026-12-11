"""Legacy Office files (.doc, .xls): converted to .docx / .xlsx with LibreOffice before they are parsed."""
import os
import shutil
import subprocess
import tempfile

from . import PipelineError

CONVERSIONS = {'.doc': '.docx', '.xls': '.xlsx'}
TIMEOUT_SECONDS = 180


def is_legacy(filename):
    return os.path.splitext(filename)[1].lower() in CONVERSIONS


def convert(filename, data):
    """Return (new file name, new bytes) for a .doc / .xls file; other files are returned unchanged."""
    stem, extension = os.path.splitext(filename)
    target = CONVERSIONS.get(extension.lower())
    if target is None:
        return filename, data
    binary = shutil.which('soffice') or shutil.which('libreoffice')
    if binary is None:
        raise PipelineError(f'"{extension}" files need LibreOffice to be converted, and it is not installed in this '
                            'environment. Save the file as .docx / .xlsx and upload it again.')
    with tempfile.TemporaryDirectory() as work:
        source = os.path.join(work, 'input' + extension.lower())
        with open(source, 'wb') as handle:
            handle.write(data)
        command = [binary, f'-env:UserInstallation=file://{work}/profile', '--headless', '--norestore',
                   '--convert-to', target.lstrip('.'), '--outdir', work, source]
        try:
            subprocess.run(command, capture_output=True, timeout=TIMEOUT_SECONDS, check=True)
        except subprocess.TimeoutExpired as exc:
            raise PipelineError(f'Converting "{filename}" took longer than {TIMEOUT_SECONDS} seconds.') from exc
        except (subprocess.CalledProcessError, OSError) as exc:
            raise PipelineError(f'"{filename}" could not be converted to {target}: {exc}') from exc
        result = os.path.join(work, 'input' + target)
        if not os.path.exists(result):
            raise PipelineError(f'"{filename}" could not be converted to {target}. The file may be damaged or password protected.')
        with open(result, 'rb') as handle:
            return stem + target, handle.read()
