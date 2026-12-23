"""Spike shadow log: record-only detection + follow-up backfill."""
import unittest

from mind_shot import spike_shadow as spike

T0 = 1_700_000_000  # arbitrary epoch, aligned enough for tests


def _candles(closes, volumes=None, start=T0):
    vols = volumes or [100.0] * len(closes)
    return [(start + i * 900, c, c, c, c, v)
            for i, (c, v) in enumerate(zip(closes, vols))]


def _flat_then(last_close, last_vol=100.0, n=30):
    """n flat closed bars at 100, then the test bar, then a forming bar."""
    closes = [100.0] * n + [last_close, last_close]
    vols = [100.0] * n + [last_vol, 1.0]
    return _candles(closes, vols)


class TestDetectSpike(unittest.TestCase):
    def test_btc_up_spike_triggers(self):
        # +2.0% in 15m on 5x volume: clears BTC 1.2% + vol 2.0x.
        event = spike.detect_spike("BTC", _flat_then(102.0, last_vol=500.0))
        self.assertIsNotNone(event)
        self.assertEqual(event["direction"], "up")
        self.assertEqual(event["price"], 102.0)
        self.assertAlmostEqual(event["ret_15m_pct"], 2.0)
        self.assertAlmostEqual(event["vol_ratio"], 5.0)
        self.assertIsNone(event["price_1h"])

    def test_down_spike_recorded_too(self):
        event = spike.detect_spike("BTC", _flat_then(98.0, last_vol=500.0))
        self.assertIsNotNone(event)
        self.assertEqual(event["direction"], "down")
        self.assertAlmostEqual(event["ret_15m_pct"], -2.0)

    def test_no_volume_no_spike(self):
        # Price move without volume confirmation is not recorded.
        self.assertIsNone(spike.detect_spike("BTC", _flat_then(102.0, last_vol=150.0)))

    def test_small_move_no_spike(self):
        self.assertIsNone(spike.detect_spike("BTC", _flat_then(100.5, last_vol=900.0)))

    def test_eth_threshold_higher_than_btc(self):
        # +1.5% clears BTC's 1.2% but not ETH's 1.8%.
        candles = _flat_then(101.5, last_vol=500.0)
        self.assertIsNotNone(spike.detect_spike("BTC", candles))
        self.assertIsNone(spike.detect_spike("ETH", candles))

    def test_60m_move_triggers_without_15m(self):
        # Steady climb: last bar +0.6% but +2.4% over the hour, volume up.
        closes = [100.0] * 26 + [100.6, 101.2, 101.8, 102.4, 102.4]
        vols = [100.0] * 29 + [400.0, 1.0]
        event = spike.detect_spike("BTC", _candles(closes, vols))
        self.assertIsNotNone(event)
        self.assertEqual(event["direction"], "up")
        self.assertGreaterEqual(event["ret_60m_pct"], 2.0)

    def test_unknown_asset_and_short_history(self):
        self.assertIsNone(spike.detect_spike("DOGE", _flat_then(102.0, 500.0)))
        self.assertIsNone(spike.detect_spike("BTC", None))
        self.assertIsNone(spike.detect_spike("BTC", _candles([100.0] * 10)))


class TestUpdateAndBackfill(unittest.TestCase):
    def _record(self, gs):
        candles = _flat_then(102.0, last_vol=500.0)
        event = spike.update_spike_shadow(gs, "BTC", candles, now_ts=T0)
        self.assertIsNotNone(event)
        return event

    def test_records_into_global_state_only(self):
        gs = {"journal": []}
        self._record(gs)
        self.assertEqual(len(gs["shadow_spikes"]), 1)
        self.assertEqual(gs["journal"], [])  # trade journal untouched

    def test_dedupe_same_move_within_4h(self):
        gs = {}
        first = self._record(gs)
        # Same candles again next poll: same bar, must not double-count.
        again = spike.update_spike_shadow(
            gs, "BTC", _flat_then(102.0, last_vol=500.0), now_ts=T0 + 900)
        self.assertIsNone(again)
        self.assertEqual(len(gs["shadow_spikes"]), 1)
        self.assertEqual(gs["shadow_spikes"][0]["ts"], first["ts"])

    def test_backfill_horizons(self):
        gs = {}
        event = self._record(gs)
        ts = event["ts"]
        later = _candles([103.02] * 30)  # +1% vs trigger price 102
        # Before 1h: nothing filled.
        spike.update_spike_shadow(gs, "BTC", later, now_ts=ts + 1800)
        self.assertIsNone(event["price_1h"])
        # At 1h: filled; 4h/24h still pending.
        spike.update_spike_shadow(gs, "BTC", later, now_ts=ts + 3600)
        self.assertEqual(event["price_1h"], 103.02)
        self.assertAlmostEqual(event["ret_1h_pct"], 1.0)
        self.assertAlmostEqual(event["dir_ret_1h_pct"], 1.0)
        self.assertIsNone(event["price_4h"])
        # At 24h: remaining horizons filled, earlier ones not overwritten.
        spike.update_spike_shadow(gs, "BTC", _candles([100.0] * 30),
                                  now_ts=ts + 24 * 3600)
        self.assertEqual(event["price_1h"], 103.02)
        self.assertEqual(event["price_24h"], 100.0)
        self.assertLess(event["dir_ret_24h_pct"], 0)

    def test_down_spike_direction_adjusted_return(self):
        gs = {}
        event = spike.update_spike_shadow(
            gs, "BTC", _flat_then(98.0, last_vol=500.0), now_ts=T0)
        spike.update_spike_shadow(gs, "BTC", _candles([96.04] * 30),
                                  now_ts=event["ts"] + 3600)
        # Price fell a further 2%: raw -2%, direction-adjusted +2%.
        self.assertAlmostEqual(event["ret_1h_pct"], -2.0)
        self.assertAlmostEqual(event["dir_ret_1h_pct"], 2.0)

    def test_cap_drops_oldest(self):
        gs = {"shadow_spikes": [
            {"asset": "ETH", "direction": "up", "ts": i, "price": 1.0}
            for i in range(spike.SPIKE_CAP)]}
        self._record(gs)
        self.assertEqual(len(gs["shadow_spikes"]), spike.SPIKE_CAP)
        self.assertEqual(gs["shadow_spikes"][-1]["asset"], "BTC")


if __name__ == "__main__":
    unittest.main()
