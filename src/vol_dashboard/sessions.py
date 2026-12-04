"""Which US session a live quote belongs to."""
from __future__ import annotations

import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr, USMemorialDay,
                                    USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday)
from pandas.tseries.offsets import CustomBusinessDay


class NYSEHolidays(AbstractHolidayCalendar):
    rules = [Holiday("New Year", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay, GoodFriday,
             USMemorialDay, Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
             Holiday("Independence Day", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
             Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


TRADING_DAY = CustomBusinessDay(calendar=NYSEHolidays())


def quote_session(now: pd.Timestamp | None = None) -> pd.Timestamp:
    """Today once the New York market has opened, the previous session before that. The scheduled runs often
    start after midnight UTC: the chains they read are still those of the evening before."""
    now = now if now is not None else pd.Timestamp.now(tz="America/New_York")
    day = now.tz_localize(None).normalize()
    if now.strftime("%H:%M") < "09:30":
        day -= pd.Timedelta(days=1)
    return TRADING_DAY.rollback(day)
