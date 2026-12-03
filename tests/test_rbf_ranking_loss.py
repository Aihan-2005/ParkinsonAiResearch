"""Regression tests for the opt-in relative-margin DeepRBF objective."""
import pytest
import torch

from utils.rbf_loss import DeepRBFLoss, deep_rbf_group_counts


def test_ranking_is_opt_in_and_original_objective_is_preserved():
    d = torch.tensor([[2., 7.], [6., 3.], [4., 12.], [8., 5.]])
    y = torch.tensor([0, 1, 2, 2])
    clinical = torch.tensor([1, 0, 0, 1])  # intentionally different known references
    parts = DeepRBFLoss(known_margin=10, reject_margin=10, beta=1,
                        require_all_groups=True).components(d, y, clinical)
    # Known: (2+3 + 3+4)/2=6; rejected: (6+7)/2=6.5.
    torch.testing.assert_close(parts['total_loss'], torch.tensor(12.5))
    assert all(v == 1 for v in deep_rbf_group_counts(y, clinical).values())


def test_relative_hinge_penalizes_wrong_order_and_preserves_reject_terms():
    d = torch.tensor([[8., 6.], [8., 6.], [4., 12.], [8., 5.]], requires_grad=True)
    y = torch.tensor([0, 1, 2, 2]); clinical = torch.tensor([0, 1, 0, 1])
    old = DeepRBFLoss(known_margin=20, reject_margin=10).components(d, y, clinical)
    new = DeepRBFLoss(known_margin=20, reject_margin=10, ranking_weight=1,
                      ranking_margin_fraction=.25, require_all_groups=True).components(d,y,clinical)
    # Control: 5+8-6=7; Parkinson: 5+6-8=3.
    torch.testing.assert_close(new['ranking_loss'], torch.tensor(5.))
    torch.testing.assert_close(new['total_loss']-old['total_loss'], torch.tensor(5.))
    torch.testing.assert_close(new['reject_loss'], old['reject_loss'])
    new['total_loss'].backward()
    assert torch.isfinite(d.grad).all()
    assert d.grad[0,0] > 0 and d.grad[0,1] < 0
    assert d.grad[1,1] > 0 and d.grad[1,0] < 0


def test_ranking_zero_when_correct_class_has_sufficient_gap():
    d = torch.tensor([[3., 9.], [10., 2.], [12., 13.], [13., 12.]])
    y = torch.tensor([0,1,2,2]); clinical = torch.tensor([0,1,0,1])
    parts = DeepRBFLoss(known_margin=20, ranking_weight=1).components(d,y,clinical)
    assert parts['ranking_loss'].item() == 0


def test_unknown_only_has_no_ranking_gradient():
    d = torch.tensor([[2., 3.], [4., 5.]], requires_grad=True)
    y = torch.tensor([2,2]); clinical = torch.tensor([0,1])
    parts = DeepRBFLoss(known_margin=20, reject_margin=10, ranking_weight=1).components(d,y,clinical)
    assert parts['ranking_loss'].item() == 0
    parts['total_loss'].backward()
    assert (d.grad < 0).all()


@pytest.mark.parametrize('kwargs', [dict(ranking_weight=-1),dict(ranking_weight=float('nan')),
                                   dict(ranking_margin_fraction=0),dict(ranking_margin_fraction=1.1)])
def test_invalid_ranking_settings(kwargs):
    with pytest.raises(ValueError):
        DeepRBFLoss(**kwargs)


def test_fold_runner_forwards_ranking_parameters(tmp_path, monkeypatch):
    import json
    from training import deep_rbf_folds as runner
    report = tmp_path / 'margins.json'
    report.write_text(json.dumps({'format_version': runner.MARGIN_REPORT_VERSION,
                                  'fold_margins': {'1': {}}}))
    manifest = tmp_path / 'manifest.csv'; manifest.touch()
    monkeypatch.setattr(runner, 'discover_baselines', lambda *a, **k: {1: tmp_path/'fold01.pt'})
    commands = []
    monkeypatch.setattr(runner.subprocess, 'run', lambda cmd, **kwargs: commands.append(cmd))
    monkeypatch.setattr('sys.argv', ['runner', '--baseline-dir', str(tmp_path),
        '--manifest', str(manifest), '--root', str(tmp_path), '--output-root', str(tmp_path/'models'),
        '--margin-report', str(report), '--fold-start', '1', '--fold-end', '1',
        '--ranking-weight', '1.0', '--ranking-margin-fraction', '0.25'])
    runner.main()
    assert len(commands) == 1
    cmd = commands[0]
    assert cmd[1:3] == ['-m', 'training.deep_rbf']
    assert cmd[cmd.index('--ranking-weight')+1] == '1.0'
    assert cmd[cmd.index('--ranking-margin-fraction')+1] == '0.25'
    assert cmd[cmd.index('--margin-report')+1] == str(report)


def test_threshold_config_does_not_mix_different_objectives():
    from evaluation.deep_rbf_thresholds import _comparable_config
    def config(fold, alpha, weight):
        return {'known_margin': alpha, 'reject_margin': alpha+1,
                'margin_calibration': {'source':'fold_specific_train_only_calibration',
                    'fold_id':fold, 'report_sha256':'abc',
                    'format_version':'deep-rbf-margin-calibration-train-only-v3-fold-specific'},
                'ranking_extension': {'version':'known-relative-hinge-v1', 'weight':weight,
                                      'margin_fraction_of_known_margin':.25}}
    assert _comparable_config(config(1,20,1),1) == _comparable_config(config(2,22,1),2)
    assert _comparable_config(config(1,20,1),1) != _comparable_config(config(2,22,2),2)
