    def reward_state(self, source_type, state):
        """Project the confirmed reward before acknowledging the shelf change."""
        if self.source_type != source_type:
            raise PotentialObservationIncomplete("饮品奖励来源与本次购买不一致")
        if self.committed:
            return state
        return consume_drink_stock(state, price=self.item.price, trekker_specified=self.item.trekker_specified)

    def commit_reward(self):
        if not self.committed:
            self.session.mark_shelf_purchased(self.item)
            self.committed = True

    def observe_return(self, confirmed_page: str | None):
        if confirmed_page in (BY_NAME["shop"].node, BY_NAME["shop_main"].node):
            self.return_page = confirmed_page
