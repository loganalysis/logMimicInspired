from detectors.balanced_detectors import BalancedLoss


def test_balanced_loss_weights_anomaly_when_anomaly_is_minority():
    loss = BalancedLoss(num_normal=100, num_anomaly=10)

    assert loss.class_weights[1] > loss.class_weights[0]
    assert loss.focal_alpha[1] > loss.focal_alpha[0]


def test_balanced_loss_weights_normal_when_normal_is_minority():
    loss = BalancedLoss(num_normal=10, num_anomaly=100)

    assert loss.class_weights[0] > loss.class_weights[1]
    assert loss.focal_alpha[0] > loss.focal_alpha[1]
