    def test_event_forecast_uses_the_live_note_rule(self):
        from custom.climb_tower_neural import event_rules
        from custom.climb_tower_neural.joint.vendor.actor.NeuralNetwork.trainer.stella.joint_current import world
        marginal = world.event_branches(105, 10502)
        self.assertEqual({branch["coin_delta"]: branch["p"] for branch in marginal},
                         {650: Fraction(200, 389), -200: Fraction(189, 389)})
        effect = dict(event_rules.note_descriptor(12002), selection="specified",
                      melody="melody_of_aqua", count=4, probability=[1, 3])
        world._note_outcomes.cache_clear()
        self.addCleanup(world._note_outcomes.cache_clear)
        with patch.dict(event_rules.RULES["note_effects"], {"12002": effect}):
            branches = world.event_branches(120, 12002)
        self.assertEqual([(b["p"], b["specified_note"], b["specified_count"]) for b in branches],
                         [(Fraction(2, 3), None, 0), (Fraction(1, 3), IDS["melody_of_aqua"], 4)])
