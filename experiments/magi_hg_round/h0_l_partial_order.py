"""Stage zero only: bounded, temporary MSC imaging admission without scoring."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import h0_t_msc_intake as intake
from . import launch_contract as contract

PIN = {'path': 'results/magi_hg/h0_l_partial_order_v1_protocol.json',
       'sha256': '3dfdae5bcc07b48a83c243702e48fc8ed32eb86eb0e12bda1779c4ac333f5584'}
need = intake._need


def validate(plan, chronology):
    expected = {}
    for subject, rows in chronology['candidate_histories'].items():
        for row in rows:
            expected[subject, row['target']] = {k: v['common_predecessors_only'] for k,v in row['k'].items()}
    actual = {(v['subject'], v['target']): v['history'] for v in plan['targets']}
    need(len(plan['targets']) == len(expected) == 12 and actual == expected, 'Partial-order mismatch')
    for subject, rows in chronology['candidate_histories'].items():
        for axis in range(2):
            seen = set(plan['initialization'][subject])
            for row in sorted(rows, key=lambda r: r['candidate_ranks'][axis]):
                target = row['target']
                need(target not in seen and set(actual[subject,target]) == {'0','1','2','4'}, 'Invalid target')
                for k, days in actual[subject,target].items():
                    need(len(days) == len(set(days)) == int(k) and set(days) <= seen, 'Future day')
                seen.add(target)


class BoundSource(intake.Source):
    def __init__(self, cfg, inventory, archive):
        super().__init__(cfg)
        self.pins = {r['path']: r for r in inventory['ledger'] if r['method'] == 'HEAD'}
        self.allowed = set(self.pins)
        self.historical = {v['source']['url']: v['source']['sha256'] for v in archive['stage0']['candidates']}
        need(len(self.allowed) == 20 and len(self.historical) == 2, 'Wrong cohort size')

    def _connection(self, url, mode):
        if mode == 'GET':
            head = self.ledger[-1]
            pin = self.pins[url.removeprefix(self.root)]
            need(head['url'] == url and all(head[k] == pin[k] for k in ('etag','version_id','object_bytes')),
                 'Version changed before GET')
        return super()._connection(url, mode)

    def fetch_msc(self, relative, dest, cap):
        record = super().fetch_msc(relative, dest, cap)
        self.allowed.remove(relative)
        with dest.open('rb') as f:
            md5 = file_digest(f, 'md5').hexdigest()
        need(md5 == self.pins[relative]['etag'].strip('"'), 'Annex digest mismatch')
        if '/ses-func01/' in relative:
            need(record['sha256'] == self.historical[record['url']], 'H0-T digest mismatch')
        record['md5'] = md5
        return record


def main():
    protocol = contract.pinned_json(PIN)
    plan, inventory, cfg, archive = (contract.pinned_json(protocol['parents'][key])
                                     for key in ('schedule','inventory','h0_t','archive'))
    need(sha256((contract.ROOT / protocol['parents']['design']['path']).read_bytes()).hexdigest()
         == protocol['parents']['design']['sha256'], 'Design drift')
    dates, current, original = map(contract.pinned_json, plan['parents'])
    validate(plan, dates)
    need(current['snapshot']['binding'] and original['crosswalk']['unchanged_across_releases'] == 20,
         'Release mismatch')
    parent = contract.pinned_json(cfg['sources']['raw_prefix'])
    cfg['transport'].update(max_gets=protocol['max_requests'], max_total_bytes=protocol['max_bytes'])
    source = BoundSource(cfg, inventory, archive)
    result = {'protocol': PIN, 'scored': False, 'promotion': 'none', 'original_axis': 'HOLD',
              'passed': False, 'runs': [], 'receipts': source.ledger,
              'source_sha256': {m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
                                for m in (intake, intake.raw, intake.raw_audit, intake.nifti, intake.prior, contract)},
              'driver_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
    with (contract.ROOT / protocol['result']).open('x') as output:
        try:
            with TemporaryDirectory() as tmp:
                standard = intake.raw_audit.fetch_templates(source, parent['templates'], Path(tmp))
                for path in sorted(source.pins):
                    subject, session = path.split('/')[:2]
                    row = {'subject': subject, 'session': session, 'status': 'incomplete'}
                    result['runs'].append(row)
                    cfg['sources']['msc']['bold_pattern'] = path
                    with TemporaryDirectory(dir=tmp) as work:
                        try:
                            intake._candidate(cfg, Path(work), parent, standard, source, subject, row)
                        except intake.nifti.AuditError:
                            if 'prefix' not in row:
                                raise
                            row['status'] = 'qc_reject'
                    print(subject, session, row['status'], flush=True)
            result['passed'] = not source.allowed and all(r['status']=='admitted' for r in result['runs'])
        except intake.prior.INPUT_ERRORS as exc:
            result['failure'] = {'kind':type(exc).__name__, 'issue':str(exc)}
        finally:
            result.update(requests=source.gets, bytes=source.bytes)
            json.dump(result, output, indent=2, allow_nan=False)
            print(file=output)
    print('Stage 0:', result['passed'], result.get('failure'))


if __name__ == '__main__':
    main()
