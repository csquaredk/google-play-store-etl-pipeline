"""Single-request adapter using the pinned scraper's protocol constants.

The upstream transport disables TLS verification, retries and hides errors.
Do not call it. Only reuse its request format, with strict local transport.
Protocol compatibility needs a permitted live smoke test before deployment.
"""
import datetime as dt
import json
import ssl
from urllib.request import Request, urlopen

# Upstream package import mutates this process-global default. Restore immediately.
_previous_context = ssl._create_default_https_context
try:
    from google_play_scraper import Sort
    from google_play_scraper.constants.request import Formats
    from google_play_scraper.constants.regex import Regex
finally:
    ssl._create_default_https_context = _previous_context


def parse_response(body):
    matches=Regex.REVIEWS.findall(body)
    if not matches:
        raise ValueError('Unrecognized review response; collection stopped')
    envelope=json.loads(matches[0])
    payload=json.loads(envelope[0][2])
    if not isinstance(payload,list) or not payload:
        raise ValueError('Missing review payload')
    items=payload[0] or []
    if not isinstance(items,list): raise ValueError('Invalid review list')
    # Expected protocol: token is last item of the penultimate payload element.
    token=payload[-2][-1] if len(payload)>=2 and isinstance(payload[-2],list) and payload[-2] else None
    if isinstance(token,list): token=None
    if token is not None and not isinstance(token,str): raise ValueError('Invalid continuation token')
    result=[]
    for item in items:
        # Do not extract account names, images or developer replies.
        row=dict(reviewId=item[0],score=item[2],content=item[4],
            at=dt.datetime.fromtimestamp(item[5][0],tz=dt.timezone.utc),
            thumbsUpCount=item[6],reviewCreatedVersion=item[10] if len(item)>10 else None)
        if not isinstance(row['reviewId'],str) or row['score'] not in [1,2,3,4,5]:
            raise ValueError('Invalid required review fields')
        result.append(row)
    return result,token


def reviews(app_id,lang='en',country='us',sort=Sort.NEWEST,count=100,continuation_token=None):
    if count<1 or count>200: raise ValueError('Single page count must be 1..200')
    body=Formats.Reviews.build_body(app_id,sort.value,count,'null','null',continuation_token)
    request=Request(Formats.Reviews.build(lang=lang,country=country),
        data=body,headers={'content-type':'application/x-www-form-urlencoded'})
    # No automatic retries: errors, rate limits and access denials propagate.
    with urlopen(request,timeout=30,context=ssl.create_default_context()) as response:
        text=response.read(10_000_001)
        if len(text)>10_000_000: raise ValueError('Response exceeds safety bound')
    return parse_response(text.decode('utf-8'))
