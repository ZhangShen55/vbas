"""为通过校验的教师增强试点模型生成发布清单。"""

import argparse
import json
from pathlib import Path

from core.teacher_depth_assets import DEFAULT_FILES, DEFAULT_MANIFEST, pilot_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_MANIFEST)
    for role, path in DEFAULT_FILES.items():
        parser.add_argument(f'--{role}', default=path, help='Path relative to the output directory')
    args = parser.parse_args()
    try:
        manifest = pilot_manifest(args.output.parent, {role: getattr(args, role) for role in DEFAULT_FILES})
        # 已有清单保留原样，以免覆盖在用的发布版本。
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream, indent=2, ensure_ascii=False)
            stream.write('\n')
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{args.output}: {exc}\n')
    print(args.output.resolve())


if __name__ == '__main__':
    main()
