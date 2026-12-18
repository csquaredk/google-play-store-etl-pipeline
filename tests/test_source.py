import json
import ssl
from urllib.error import HTTPError
from unittest.mock import Mock
import pytest
import play_source as s


def response(items,token=None):
    payload=[items,None,[token],None]
    return ")]}'\n\n"+json.dumps([[None,None,json.dumps(payload)]])


def test_parser_does_not_extract_accounts_and_uses_utc():
    item=['id',['PRIVATE NAME'],1,None,'Checkout is broken',[1782864000],0,None,None,None,'1.0']
    rows,token=s.parse_response(response([item],'next'))
    assert token=='next' and rows[0]['reviewId']=='id'
    assert 'userName' not in rows[0]
    assert rows[0]['at'].utcoffset().total_seconds()==0
    assert s.parse_response(response([]))==([],None)


def test_denial_not_retried(monkeypatch):
    mock=Mock(side_effect=HTTPError('https://example.invalid',429,'rate limit',{},None))
    monkeypatch.setattr(s,'urlopen',mock)
    with pytest.raises(HTTPError): s.reviews('test')
    assert mock.call_count==1
    assert mock.call_args.kwargs['timeout']==30
    context=mock.call_args.kwargs['context']
    assert context.verify_mode==ssl.CERT_REQUIRED and context.check_hostname


def test_malformed_response_is_failure():
    with pytest.raises(ValueError): s.parse_response('access denied')
    with pytest.raises(ValueError): s.parse_response(")]}'\n\n"+json.dumps([[None,None,'null']]))
