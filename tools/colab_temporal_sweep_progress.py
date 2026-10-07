from pathlib import Path
import json
import re

pid_file = Path('/content/temporal_refinement_m_sweep_full.pid')
log_file = Path('/content/temporal_refinement_m_sweep_full.log')
output = Path('/content/temporal_refinement_m_sweep')
pid = int(pid_file.read_text()) if pid_file.exists() else None
stat = Path(f'/proc/{pid}/stat')
state = stat.read_text().split()[2] if stat.exists() else None
summary_path = output / 'summary.json'
summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
lines = log_file.read_text(errors='replace').splitlines() if log_file.exists() else []
step_line = next((line for line in reversed(lines) if line.startswith('Step ')), None)
match = re.match(r'Step (\d+) \[(.*?)\]', step_line or '')
print(json.dumps({
    'pid': pid,
    'process_state': state,
    'process_alive': bool(state and state != 'Z'),
    'protocol_status': (json.loads((output / 'protocol.json').read_text()).get('run_status')
                        if (output / 'protocol.json').exists() else None),
    'summary_status': summary.get('run_status') if summary else None,
    'completed_m_values': [run['M'] for run in summary.get('runs', [])] if summary else [],
    'latest_phase': match.group(2) if match else None,
    'latest_step_in_phase': int(match.group(1)) if match else None,
    'last_complete_line': next((line for line in reversed(lines) if line.startswith('[complete]')), None),
    'latest_log_lines': lines[-4:],
}, indent=2))
