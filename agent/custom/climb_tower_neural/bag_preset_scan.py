    def detail_target(self, raw):
        image = self.reader.record_frame(raw)
        target = self.reader.detail_target()
        if target is None:
            return None
        self.target = target
        self.old_title = clean_name(self._title(image), keep_long_vowel=True)
        self.alternate = None
        self._observe_title(None)
        if not self.old_title and not selected_card(image, target.box):
            return None
        return self._click_card(target.box)

    def detail_title(self, raw):
        image = self.reader.record_frame(raw)
        text = self._selected_title(image, self.target.box)
        key = clean_name(text, keep_long_vowel=True)
        valid = key and (key != self.old_title or self.target.matches_list_name(key))
        if not self._observe_title(key if valid else None):
            return None
        self.reader.confirm_detail(self.target, text, image)
        return HIT
